#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""

1) Simulated episodes of an underlying asset price process:
   - Geometric Brownian Motion (GBM): Section 4
   - Stochastic volatility process (a SABR-like special case with beta=1): Section 5

2) Hedging a SHORT European call option with proportional transaction costs:
   - State: (previous holding H_{i-1}, price S_i, time-to-maturity) : Section 3
   - Action: next holding H_i (continuous) : Section 3
   - Accounting P&L cost formulation (preferred in the paper): Section 3.1
     (we implement costs; i.e., negative reward)

3) Risk-averse objective based on mean and standard deviation of total hedging cost:
   Y(t) = E(C_t) + c * sqrt( E(C_t^2) - (E(C_t))^2 ) : Equation (5)

4) Two Q-functions:
   - Q1 approximates E(C_t)      : Section 3.4
   - Q2 approximates E(C_t^2)    : Section 3.4
   and action selection/policy update uses:
   F(s,a) = Q1 + c*sqrt(Q2 - Q1^2) : Equation (6)

5) Continuous-action RL using an actor-critic approach inspired by DPG / Deep DPG:
   - Actor: a = pi(s; theta)
   - Critics: Q1(s,a; w1), Q2(s,a; w2)
   - Critic targets (from paper Section 3.4):
       target_Q1 = cost_{t+1} + gamma * Q1(s_{t+1}, pi(s_{t+1}))
       target_Q2 = cost_{t+1}^2 + gamma^2 * Q2(s_{t+1}, pi(s_{t+1}))
                   + 2*gamma*cost_{t+1}*Q1(s_{t+1}, pi(s_{t+1}))
     (we set gamma=1 by default, matching the exposition in Section 3)

6) Benchmarks:
   - Delta hedging under Black-Scholes (practitioner delta): Section 5 footnote 11
     delta = e^{-qT} * N(d1). We set q=0 by default => delta=N(d1).
   - RL hedging strategy learned from simulation episodes.

USAGE
-----
Run training (default GBM):
    python deep_hedging_rl.py

Try stochastic volatility generation:
    python deep_hedging_rl.py --process sv

After training, it runs a quick evaluation comparing:
    - Delta hedging
    - RL hedging
"""

import math
import random
import argparse
from dataclasses import dataclass
from collections import deque

import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim


# ============================================================
# 1) Black-Scholes helper functions (used for accounting P&L)
# ============================================================

def _norm_cdf(x: float) -> float:
    """Standard normal CDF using erf (sufficient for this project)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call_price(S: float, K: float, r: float, q: float, sigma: float, tau: float) -> float:
    """
    Black-Scholes call price (Equation (7) in the paper with dividend yield q).
    C = S*e^{-q tau} N(d1) - K e^{-r tau} N(d2)

    If tau <= 0, return intrinsic value max(S-K,0).
    """
    if tau <= 0.0:
        return max(S - K, 0.0)
    if sigma <= 1e-12:
        # Near-zero vol: approximate by discounted intrinsic under forward drift
        return max(S * math.exp(-q * tau) - K * math.exp(-r * tau), 0.0)

    sqrt_tau = math.sqrt(tau)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau

    return S * math.exp(-q * tau) * _norm_cdf(d1) - K * math.exp(-r * tau) * _norm_cdf(d2)


def bs_call_delta_practitioner(S: float, K: float, r: float, q: float, sigma: float, tau: float) -> float:
    """
    Practitioner delta for a European call under Black-Scholes:
    delta = e^{-q tau} N(d1)  (paper Section 5 footnote 11)

    If tau<=0, delta is 1 if in the money else 0 (at expiry).
    """
    if tau <= 0.0:
        return 1.0 if S > K else 0.0
    if sigma <= 1e-12:
        # With ~0 vol, delta is like a step; use ITM indicator under discounted terms
        return 1.0 if S * math.exp(-q * tau) > K * math.exp(-r * tau) else 0.0

    sqrt_tau = math.sqrt(tau)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * tau) / (sigma * sqrt_tau)
    return math.exp(-q * tau) * _norm_cdf(d1)


# ============================================================
# 2) Environment: episodes + accounting P&L cost
# ============================================================

@dataclass
class HedgingParams:
    # Option contract
    K: float = 100.0           # strike
    T: float = 1.0 / 12.0      # maturity in years (e.g., 1 month ~ 1/12)
    # Market rates (paper examples often set r=q=0 in tables)
    r: float = 0.0
    q: float = 0.0
    # Trading cost as proportion of traded notional (kappa in Section 3.1)
    kappa: float = 0.01
    # Objective coefficient c (Equation (5))
    c_risk: float = 1.5
    # Discount factor gamma (paper sets gamma=1 for exposition in Section 3)
    gamma: float = 1.0
    # Hedging frequency: number of steps
    n_steps: int = 21          # e.g., about daily trading in 1-month (roughly)
    # Underlying process parameters (GBM)
    mu: float = 0.05           # real-world drift used for path simulation (paper uses mu=5%)
    sigma0: float = 0.20       # initial vol (20%)
    # Stochastic volatility parameters (Section 5)
    vvol: float = 0.60         # v (vol of vol)
    rho: float = -0.4          # correlation between z1 and z2
    # Notional scaling for "shares underlying the option"
    # The paper sometimes speaks in percent of underlying; here we treat 1 option on 1 share.
    # You can scale this externally by multiplying actions/holdings.
    contract_size: float = 1.0


class DeepHedgingEnv:
    """
    Environment that generates one simulated price episode and computes period costs
    using the Accounting P&L formulation (Section 3.1).

    State at time i:
        (H_{i-1}, S_i, tau_i)
    Action at time i:
        H_i  (holding for next period)
    """

    def __init__(self, params: HedgingParams, process: str = "gbm"):
        self.p = params
        assert process in ("gbm", "sv"), "process must be 'gbm' or 'sv'"
        self.process = process

        # Time step size
        self.dt = self.p.T / self.p.n_steps

        # Internal episode variables (set/reset each episode)
        self.i = 0               # current step index
        self.S = None            # current underlying price
        self.sigma = None        # current instantaneous volatility (for sv process)
        self.H_prev = 0.0        # holding over previous period (H_{i-1})
        self.tau = None          # time to maturity
        self.V = None            # option value at current time (for accounting P&L)
        self.done = False

    def reset(self, S0: float = 100.0):
        """
        Start a new episode at time 0, with initial price S0.

        In paper Section 3.1 there is also:
          - initial cost for setting up hedge: kappa |S0 H0|
        We include that when first action is taken (step 0) as part of the first cost.
        """
        self.i = 0
        self.S = float(S0)
        self.sigma = float(self.p.sigma0)  # initial sigma for sv case
        self.H_prev = 0.0
        self.tau = self.p.T
        # Use Black-Scholes valuation for the option (accounting P&L uses Vi)
        self.V = -bs_call_price(self.S, self.p.K, self.p.r, self.p.q, self.p.sigma0, self.tau)
        # NOTE: V is negative because we hedge a SHORT call (paper Section 3).
        self.done = False

        return self._get_state()

    def _get_state(self):
        """
        State definition in Section 3:
            1) holding during previous period (H_{i-1})
            2) asset price S_i
            3) time to maturity
        """
        return np.array([self.H_prev, self.S, self.tau], dtype=np.float32)

    def _step_price(self):
        """
        Simulate S_{i+1} (and sigma_{i+1} if sv) over one dt.

        GBM:
            dS = mu S dt + sigma S dZ

        Stochastic vol (Section 5):
            dS = mu S dt + sigma S dZ1
            dσ = v σ dZ2
        with corr(dZ1,dZ2)=rho
        """
        dt = self.dt
        if self.process == "gbm":
            z = np.random.normal()
            S_next = self.S * math.exp((self.p.mu - 0.5 * self.p.sigma0**2) * dt + self.p.sigma0 * math.sqrt(dt) * z)
            sigma_next = self.sigma  # unchanged
            return S_next, sigma_next

        # "sv" case
        z1 = np.random.normal()
        z2 = np.random.normal()

        # Correlate z2 with z1: z2_corr = rho*z1 + sqrt(1-rho^2)*z2
        z2c = self.p.rho * z1 + math.sqrt(max(1.0 - self.p.rho**2, 0.0)) * z2

        # Update sigma (lognormal-ish since dσ = v σ dZ2)
        sigma_next = self.sigma * math.exp(-0.5 * (self.p.vvol**2) * dt + self.p.vvol * math.sqrt(dt) * z2c)

        # Update S using current sigma (paper writes dS uses sigma)
        sigma_for_S = self.sigma
        S_next = self.S * math.exp((self.p.mu - 0.5 * sigma_for_S**2) * dt + sigma_for_S * math.sqrt(dt) * z1)

        return S_next, sigma_next

    def step(self, H_next: float):
        """
        One hedging step.

        Given action H_i = H_next (holding for next period),
        simulate next price and compute *cost* using accounting P&L formulation.

        Paper (Section 3.1) writes rewards (negative costs) as:
            R_{i+1} = V_{i+1} - V_i + H_i (S_{i+1}-S_i) - kappa |S_{i+1}(H_{i+1}-H_i)|
        plus:
            initial reward: -kappa|S0 H0|
            final reward:   -kappa|S_n H_n|  (liquidation at end)

        We implement COSTS (not rewards), so we negate the P&L expression:
            cost_{i+1} = -(V_{i+1} - V_i + H_i (S_{i+1}-S_i)) + kappa|S_{i+1}(H_{i+1}-H_i)|
        For the hedge rebalancing transaction cost, the paper uses S_{i+1} (note).
        """
        if self.done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        # Current step index i uses current state (H_prev, S, tau)
        S_i = self.S
        tau_i = self.tau
        V_i = self.V

        # The action is the holding for the next period (H_i)
        H_i = float(H_next)

        # Simulate to next time step
        S_next, sigma_next = self._step_price()

        # Decrease time to maturity
        tau_next = max(tau_i - self.dt, 0.0)

        # Option valuation for accounting P&L: paper uses Vi (a pricing model is needed here).
        # Hybrid approach: you may generate prices with stochastic vol but still revalue with BS (Section 3.3, 5).
        # We use Black-Scholes with constant sigma0 (simple valuation model).
        V_next = -bs_call_price(S_next, self.p.K, self.p.r, self.p.q, self.p.sigma0, tau_next)

        # --- Trading cost for changing position from H_prev (holding over last period) to H_i (new holding) ---
        # Paper's period cost term uses S_{i+1}*(H_{i+1}-H_i) inside abs in reward definition.
        # When computing the cost for trading at the boundary into the next period,
        # we follow the paper's structure with S_next and change in holdings.
        trade_notional = S_next * (H_i - self.H_prev) * self.p.contract_size
        trading_cost = self.p.kappa * abs(trade_notional)

        # --- P&L change of hedged position over the period ---
        # Hedged position is option + holding*stock.
        # Change in option value: V_next - V_i
        # Stock P&L over period using holding over the period:
        # The paper writes Hi(S_{i+1}-S_i). Here Hi corresponds to holding between i and i+1.
        # Since we set action H_i at time i, we use H_i for this stock P&L term.
        pnl_change = (V_next - V_i) + (H_i * self.p.contract_size) * (S_next - S_i)

        # COST is negative of pnl_change plus transaction costs (since reward = pnl_change - trading_cost)
        step_cost = -pnl_change + trading_cost

        # Handle initial setup trading cost (paper: initial reward -kappa|S0H0|)
        # In our cost language, add +kappa|S0H0| at the first step *in addition* if desired.
        # But we already charged trading_cost based on change from H_prev=0 to H_i using S_next.
        # The paper explicitly has initial cost based on S0; to mirror that, add an adjustment at i=0.
        if self.i == 0:
            step_cost += self.p.kappa * abs(S_i * H_i * self.p.contract_size)

        # Update internal state to next
        self.i += 1
        self.S = S_next
        self.sigma = sigma_next
        self.H_prev = H_i
        self.tau = tau_next
        self.V = V_next

        # If we reached maturity, we must incorporate final liquidation cost (paper: -kappa|S_n H_n|)
        # In cost terms: +kappa|S_n H_n| at the end.
        if self.i >= self.p.n_steps or self.tau <= 0.0:
            # Add liquidation cost for closing the hedge at end of episode:
            step_cost += self.p.kappa * abs(self.S * self.H_prev * self.p.contract_size)
            self.done = True

        next_state = self._get_state()
        return next_state, float(step_cost), self.done


# ============================================================
# 3) Replay buffer (experience replay; paper Section 2.5)
# ============================================================

class ReplayBuffer:
    """
    Simple replay buffer for experience replay (Section 2.5).
    We store transitions (s, a, cost, s', done).
    """

    def __init__(self, capacity: int = 200_000):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, cost, sp, done):
        self.buf.append((s, a, cost, sp, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        s, a, c, sp, d = zip(*batch)
        return (
            np.stack(s).astype(np.float32),
            np.array(a, dtype=np.float32).reshape(-1, 1),
            np.array(c, dtype=np.float32).reshape(-1, 1),
            np.stack(sp).astype(np.float32),
            np.array(d, dtype=np.float32).reshape(-1, 1),
        )

    def __len__(self):
        return len(self.buf)


# ============================================================
# 4) Actor/Critic networks (Deep DPG-style; paper Section 2.6)
# ============================================================

class MLP(nn.Module):
    """Basic MLP used for actor/critic."""
    def __init__(self, in_dim: int, out_dim: int, hidden=(128, 128), activation=nn.ReLU):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(activation())
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Actor(nn.Module):
    """
    Actor pi(s; theta): outputs continuous hedge holding H.
    We apply tanh squashing then scale by a max_position.

    NOTE: The paper works in % of underlying / shares. We choose a bounded range [-Hmax, +Hmax].
    """
    def __init__(self, state_dim: int, max_position: float = 2.0):
        super().__init__()
        self.body = MLP(state_dim, 1, hidden=(128, 128))
        self.max_position = float(max_position)

    def forward(self, s):
        x = self.body(s)
        # Squash and scale
        return torch.tanh(x) * self.max_position


class Critic(nn.Module):
    """
    Critic Q(s,a; w): takes state and action as input and outputs scalar.
    We will instantiate two critics: Q1 and Q2 (Section 3.4).
    """
    def __init__(self, state_dim: int, action_dim: int = 1):
        super().__init__()
        self.net = MLP(state_dim + action_dim, 1, hidden=(256, 256))

    def forward(self, s, a):
        x = torch.cat([s, a], dim=-1)
        return self.net(x)


# ============================================================
# 5) Dual-Critic DPG Agent aligned with Section 3.4
# ============================================================

class DualCriticDPGAgent:
    """
    - Two critics Q1, Q2 estimating E(C) and E(C^2)
    - Actor updated to minimize F(s,a) = Q1 + c*sqrt(Q2 - Q1^2)
    - Critic targets:
        target_Q1 = cost + gamma * Q1'(s', pi'(s'))
        target_Q2 = cost^2 + gamma^2 * Q2'(s', pi'(s')) + 2*gamma*cost*Q1'(s', pi'(s'))
    """

    def __init__(
        self,
        state_dim: int,
        c_risk: float,
        gamma: float,
        max_position: float = 2.0,
        actor_lr: float = 1e-4,
        critic_lr: float = 1e-3,
        tau_soft: float = 0.005,
        device: str = "cpu",
    ):
        self.device = torch.device(device)

        self.c_risk = float(c_risk)
        self.gamma = float(gamma)
        self.tau_soft = float(tau_soft)

        # Main networks
        self.actor = Actor(state_dim, max_position=max_position).to(self.device)
        self.q1 = Critic(state_dim).to(self.device)
        self.q2 = Critic(state_dim).to(self.device)

        # Target networks (Deep Q-learning stability idea used in Deep DPG; Section 2.5/2.6)
        self.actor_t = Actor(state_dim, max_position=max_position).to(self.device)
        self.q1_t = Critic(state_dim).to(self.device)
        self.q2_t = Critic(state_dim).to(self.device)

        # Initialize targets = main
        self._hard_update(self.actor_t, self.actor)
        self._hard_update(self.q1_t, self.q1)
        self._hard_update(self.q2_t, self.q2)

        # Optimizers
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.q1_opt = optim.Adam(self.q1.parameters(), lr=critic_lr)
        self.q2_opt = optim.Adam(self.q2.parameters(), lr=critic_lr)

        # For numerical stability in sqrt
        self.eps = 1e-8

    @staticmethod
    def _hard_update(target: nn.Module, source: nn.Module):
        target.load_state_dict(source.state_dict())

    def _soft_update(self, target: nn.Module, source: nn.Module):
        """Soft update: target = tau*source + (1-tau)*target."""
        tau = self.tau_soft
        with torch.no_grad():
            for tp, sp in zip(target.parameters(), source.parameters()):
                tp.data.mul_(1.0 - tau)
                tp.data.add_(tau * sp.data)

    def act(self, state_np: np.ndarray, noise_std: float = 0.0):
        """
        Produce an action (hedge holding) from the actor.
        Exploration is implemented by adding Gaussian noise
        """
        s = torch.tensor(state_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            a = self.actor(s).cpu().numpy().reshape(-1)[0]
        if noise_std > 0.0:
            a += np.random.normal(0.0, noise_std)
        return float(a)

    def _F(self, q1_val: torch.Tensor, q2_val: torch.Tensor) -> torch.Tensor:
        """
        F(s,a) = Q1 + c*sqrt(Q2 - Q1^2)  (Equation (6)).
        We clamp inside sqrt for numerical stability.
        """
        var = torch.clamp(q2_val - q1_val * q1_val, min=self.eps)
        return q1_val + self.c_risk * torch.sqrt(var)

    def train_step(self, replay: ReplayBuffer, batch_size: int = 256):
        """
        One gradient update using a replay batch:
        - Update Q1 and Q2 by minimizing squared errors vs targets (Section 3.4)
        - Update Actor by minimizing F(s, pi(s))
        - Soft-update targets
        """
        if len(replay) < batch_size:
            return {}

        s_np, a_np, c_np, sp_np, d_np = replay.sample(batch_size)

        s = torch.tensor(s_np, dtype=torch.float32, device=self.device)
        a = torch.tensor(a_np, dtype=torch.float32, device=self.device)
        cost = torch.tensor(c_np, dtype=torch.float32, device=self.device)
        sp = torch.tensor(sp_np, dtype=torch.float32, device=self.device)
        done = torch.tensor(d_np, dtype=torch.float32, device=self.device)

        # ===== Target computation (paper Section 3.4) =====
        with torch.no_grad():
            ap = self.actor_t(sp)  # pi'(s')
            q1p = self.q1_t(sp, ap)
            q2p = self.q2_t(sp, ap)

            gamma = self.gamma
            # If terminal, no continuation
            not_done = 1.0 - done

            target_q1 = cost + not_done * (gamma * q1p)
            # target_q2 = cost^2 + gamma^2*Q2' + 2*gamma*cost*Q1'
            target_q2 = (cost * cost) + not_done * ((gamma * gamma) * q2p + 2.0 * gamma * cost * q1p)

        # ===== Critic 1 update: minimize (target_q1 - Q1(s,a))^2 =====
        q1_now = self.q1(s, a)
        q1_loss = torch.mean((target_q1 - q1_now) ** 2)

        self.q1_opt.zero_grad()
        q1_loss.backward()
        self.q1_opt.step()

        # ===== Critic 2 update: minimize (target_q2 - Q2(s,a))^2 =====
        q2_now = self.q2(s, a)
        q2_loss = torch.mean((target_q2 - q2_now) ** 2)

        self.q2_opt.zero_grad()
        q2_loss.backward()
        self.q2_opt.step()

        # ===== Actor update: minimize F(s, pi(s)) =====
        a_pi = self.actor(s)
        q1_pi = self.q1(s, a_pi)
        q2_pi = self.q2(s, a_pi)
        F_pi = self._F(q1_pi, q2_pi)
        actor_loss = torch.mean(F_pi)

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # ===== Soft update targets =====
        self._soft_update(self.actor_t, self.actor)
        self._soft_update(self.q1_t, self.q1)
        self._soft_update(self.q2_t, self.q2)

        return {
            "q1_loss": float(q1_loss.item()),
            "q2_loss": float(q2_loss.item()),
            "actor_loss": float(actor_loss.item()),
        }


# ============================================================
# 6) Benchmarks: delta hedging episode cost
# ============================================================

def run_episode_delta_hedge(env: DeepHedgingEnv, S0: float = 100.0):
    """
    Run one episode using practitioner delta hedging (Black-Scholes delta) as benchmark.
    We compute total cost by stepping the environment with action H_i = delta(S_i, tau_i).
    """
    s = env.reset(S0=S0)
    total_cost = 0.0

    while True:
        H_prev, S_i, tau_i = float(s[0]), float(s[1]), float(s[2])
        # Practitioner delta (Section 5 footnote 11)
        delta = bs_call_delta_practitioner(
            S=S_i,
            K=env.p.K,
            r=env.p.r,
            q=env.p.q,
            sigma=env.p.sigma0,  # "practitioner delta" uses implied vol; here we use constant sigma0 as in hybrid.
            tau=tau_i,
        )
        # Short call hedge typically holds +delta shares (to offset negative delta of short call).
        # This benchmark is about holding delta shares per option.
        H_i = delta

        sp, cost, done = env.step(H_i)
        total_cost += cost
        s = sp
        if done:
            break

    return total_cost


def run_episode_rl_hedge(env: DeepHedgingEnv, agent: DualCriticDPGAgent, S0: float = 100.0, noise_std: float = 0.0):
    """Run one episode using the agent's learned actor policy."""
    s = env.reset(S0=S0)
    total_cost = 0.0

    while True:
        H_i = agent.act(s, noise_std=noise_std)
        sp, cost, done = env.step(H_i)
        total_cost += cost
        s = sp
        if done:
            break

    return total_cost


# ============================================================
# 7) Training loop (episodes) + evaluation (mean/std/Y(0))
# ============================================================

def evaluate_policy(env_ctor, agent=None, n_eval: int = 2000, S0: float = 100.0):
    """
    Evaluate either delta hedge (if agent is None) or RL policy (if agent is provided)
    over n_eval episodes. Return mean cost, std cost, and objective Y(0) (Equation 5).
    """
    costs = []
    for _ in range(n_eval):
        env = env_ctor()
        if agent is None:
            c = run_episode_delta_hedge(env, S0=S0)
        else:
            c = run_episode_rl_hedge(env, agent, S0=S0, noise_std=0.0)
        costs.append(c)

    costs = np.array(costs, dtype=np.float64)
    mean = float(np.mean(costs))
    std = float(np.std(costs, ddof=0))
    # Equation (5): Y = E(C) + c * sqrt(E(C^2) - E(C)^2)
    # Here sqrt(E(C^2) - E(C)^2) == std by definition (population std).
    # We still compute the paper's form explicitly.
    E_C2 = float(np.mean(costs * costs))
    Y = mean + env_ctor().p.c_risk * math.sqrt(max(E_C2 - mean * mean, 0.0))
    return mean, std, Y


def train(
    process: str = "gbm",
    episodes: int = 8000,
    warmup_steps: int = 2000,
    batch_size: int = 256,
    max_position: float = 2.0,
    noise_std: float = 0.10,
    device: str = "cpu",
):
    """
    Main training routine.

    - Uses accounting P&L environment
    - Collects transitions into replay buffer
    - Updates dual critics + actor
    """
    # Paper-like parameters (you can edit)
    p = HedgingParams(
        K=100.0,
        T=1.0 / 12.0,      # one-month option (like Table 1 / Table 3)
        r=0.0,
        q=0.0,
        kappa=0.01,        # trading cost 1% (Tables)
        c_risk=1.5,        # c=1.5 (Section 4)
        gamma=1.0,         # paper sets gamma=1 for ease
        n_steps=21,        # approximate daily hedging in a month
        mu=0.05,
        sigma0=0.20,
        vvol=0.60,
        rho=-0.4,
        contract_size=1.0,
    )

    def make_env():
        return DeepHedgingEnv(p, process=process)

    # Initialize agent and replay
    state_dim = 3
    agent = DualCriticDPGAgent(
        state_dim=state_dim,
        c_risk=p.c_risk,
        gamma=p.gamma,
        max_position=max_position,
        actor_lr=1e-4,
        critic_lr=1e-3,
        tau_soft=0.005,
        device=device,
    )
    replay = ReplayBuffer(capacity=200_000)

    # Training loop
    total_steps = 0
    for ep in range(1, episodes + 1):
        env = make_env()
        s = env.reset(S0=100.0)
        ep_cost_sum = 0.0

        while True:
            # Exploration (Section 2.4 / 2.6): add noise to actions during training
            # (The paper discusses exploration and exploitation; exact noise process is not specified.)
            a = agent.act(s, noise_std=noise_std)

            sp, cost, done = env.step(a)
            ep_cost_sum += cost

            replay.push(s, a, cost, sp, done)
            s = sp
            total_steps += 1

            # After enough experience, start training updates
            if total_steps > warmup_steps:
                agent.train_step(replay, batch_size=batch_size)

            if done:
                break

        # Light progress reporting
        if ep % 200 == 0:
            print(f"[train] ep={ep:5d}/{episodes}  last_ep_total_cost={ep_cost_sum:.4f}  replay_size={len(replay)}")

    # After training: evaluate against delta hedging benchmark
    print("\n=== Evaluation (paper-style: mean cost, std cost, Y(0)) ===")

    mean_d, std_d, Y_d = evaluate_policy(make_env, agent=None, n_eval=2000, S0=100.0)
    print(f"Delta hedging: mean={mean_d:.6f}, std={std_d:.6f}, Y(0)={Y_d:.6f}")

    mean_rl, std_rl, Y_rl = evaluate_policy(make_env, agent=agent, n_eval=2000, S0=100.0)
    print(f"RL hedging:    mean={mean_rl:.6f}, std={std_rl:.6f}, Y(0)={Y_rl:.6f}")

    improvement = (Y_d - Y_rl) / (Y_d + 1e-12)
    print(f"Y(0) improvement (paper last-column style): {100.0*improvement:.2f}%")

    return agent


# ============================================================
# 8) CLI entry point
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--process", choices=["gbm", "sv"], default="gbm",
                        help="Underlying simulation process: gbm (Section 4) or sv (Section 5)")
    parser.add_argument("--episodes", type=int, default=8000, help="Training episodes")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    args = parser.parse_args()

    # Make results deterministic-ish if desired
    seed = 123
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train(process=args.process, episodes=args.episodes, device=args.device)


if __name__ == "__main__":
    main()
