import io
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# =====================================================================
# 1. DEFINISI LINGKUNGAN SIMULASI (ENVIRONMENT SETUP) - LANGKAH 1
# =====================================================================
class DeliveryGridEnv:
    """
    Lingkungan Grid 5x5 untuk Kurir Pengiriman Paket:
    - Grid: 5x5 (25 posisi koordinat: baris 0-4, kolom 0-4)
    - Status Paket: 0 (Belum diambil), 1 (Sudah diambil)
    - Level Baterai: 1 (Cukup: > 6 langkah), 0 (Kritis: <= 6 langkah)
    Total State: 25 * 2 * 2 = 100 states
    Action Space (5 aksi):
      0: Atas, 1: Bawah, 2: Kiri, 3: Kanan, 4: Ambil/Turunkan Paket
    """
    def __init__(self, start_pos=(0, 0), pickup_pos=(0, 4), dropoff_pos=(4, 4), obstacles=None, max_battery=14):
        self.grid_size = 5
        self.start_pos = start_pos
        self.pickup_pos = pickup_pos
        self.dropoff_pos = dropoff_pos
        self.obstacles = obstacles if obstacles is not None else [(1, 1), (2, 1), (2, 3), (3, 3)]
        self.max_battery = max_battery
        self.state_size = 100
        self.action_size = 5
        self.reset()

    def reset(self):
        self.agent_pos = self.start_pos
        self.has_package = 0
        self.battery_steps = self.max_battery
        return self._get_state()

    def _get_battery_level(self):
        return 1 if self.battery_steps > 6 else 0

    def _get_state(self):
        r, c = self.agent_pos
        pos_idx = r * self.grid_size + c  # 0..24
        bat_lvl = self._get_battery_level() # 0 atau 1
        # Encoding diskrit unik 0..99
        return (pos_idx * 4) + (self.has_package * 2) + bat_lvl

    def decode_state(self, state):
        bat_lvl = state % 2
        has_pkg = (state // 2) % 2
        pos_idx = state // 4
        r, c = divmod(pos_idx, self.grid_size)
        return (r, c), has_pkg, bat_lvl

    def step(self, action):
        r, c = self.agent_pos
        reward = -1  # Biaya per langkah agar agen mencari rute tercepat
        done = False
        info = "Bergerak normal"

        self.battery_steps -= 1

        # Aksi Navigasi (0: Atas, 1: Bawah, 2: Kiri, 3: Kanan)
        if action in [0, 1, 2, 3]:
            nr, nc = r, c
            if action == 0: nr -= 1
            elif action == 1: nr += 1
            elif action == 2: nc -= 1
            elif action == 3: nc += 1

            # Cek batas dinding grid
            if nr < 0 or nr >= self.grid_size or nc < 0 or nc >= self.grid_size:
                reward = -5
                info = "Menabrak batas dinding!"
            else:
                self.agent_pos = (nr, nc)
                if self.agent_pos in self.obstacles:
                    reward = -10
                    done = True
                    info = "Terjebak kemacetan/hambatan jalan! Episode gagal."

        # Aksi 4: Pick-up / Drop-off Paket
        elif action == 4:
            if self.has_package == 0 and self.agent_pos == self.pickup_pos:
                self.has_package = 1
                reward = 5
                info = "Berhasil mengambil paket (Pick-up)!"
            elif self.has_package == 1 and self.agent_pos == self.dropoff_pos:
                reward = 20
                done = True
                info = "Berhasil mengantarkan paket ke tujuan (Goal)!"
            else:
                reward = -5
                info = "Aksi Pick-up/Drop-off di lokasi yang salah!"

        # Cek kondisi baterai habis sebelum tujuan tercapai
        if not done and self.battery_steps <= 0:
            reward = -10
            done = True
            info = "Baterai kendaraan habis di tengah jalan!"

        new_state = self._get_state()
        return new_state, reward, done, info


# =====================================================================
# 2. ALGORITMA Q-LEARNING & EKSPERIMEN HIPERPARAMETER - LANGKAH 2 & 5
# =====================================================================
def train_q_learning(env, alpha=0.8, gamma=0.9, epsilon_start=1.0, min_epsilon=0.01,
                     decay_rate=0.002, episodes=3000, max_steps=40):
    q_table = np.zeros((env.state_size, env.action_size))
    rewards_per_episode = []
    epsilon = epsilon_start

    for ep in range(episodes):
        state = env.reset()
        total_reward = 0

        for _ in range(max_steps):
            # Strategi Epsilon-Greedy
            if np.random.uniform(0, 1) < epsilon:
                action = np.random.randint(0, env.action_size)  # Eksplorasi
            else:
                action = int(np.argmax(q_table[state, :]))     # Eksploitasi

            new_state, reward, done, _ = env.step(action)

            # Persamaan Bellman
            old_q = q_table[state, action]
            max_future_q = 0.0 if done else np.max(q_table[new_state, :])
            q_table[state, action] = (1 - alpha) * old_q + alpha * (reward + gamma * max_future_q)

            state = new_state
            total_reward += reward

            if done:
                break

        rewards_per_episode.append(total_reward)
        # Peluruhan Epsilon secara eksponensial
        epsilon = min_epsilon + (epsilon_start - min_epsilon) * np.exp(-decay_rate * ep)

    return q_table, rewards_per_episode


def simulate_optimal_route(env, q_table, max_steps=30):
    """Menjalankan agen dengan kebijakan optimal murni (Exploitation) untuk demo web."""
    state = env.reset()
    trajectory = []
    total_reward = 0
    action_names = {0: "Atas (↑)", 1: "Bawah (↓)", 2: "Kiri (←)", 3: "Kanan (→)", 4: "Ambil/Antar (★)"}

    trajectory.append({
        "step": 0,
        "pos": list(env.agent_pos),
        "has_package": env.has_package,
        "battery": env.battery_steps,
        "action": "Start",
        "reward": 0,
        "total_reward": 0,
        "info": "Kurir bersiap di titik awal."
    })

    for step in range(1, max_steps + 1):
        action = int(np.argmax(q_table[state, :]))
        new_state, reward, done, info = env.step(action)
        total_reward += reward

        trajectory.append({
            "step": step,
            "pos": list(env.agent_pos),
            "has_package": env.has_package,
            "battery": env.battery_steps,
            "action": action_names[action],
            "reward": reward,
            "total_reward": total_reward,
            "info": info
        })

        state = new_state
        if done:
            break

    return trajectory


# =====================================================================
# 3. VISUALISASI KURVA PEMBELAJARAN & POLICY HEATMAP - LANGKAH 3 & 4
# =====================================================================
def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def plot_learning_curve(rewards_main, rewards_exp=None, exp_label=""):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    window = 100
    ma_main = pd.Series(rewards_main).rolling(window=window, min_periods=1).mean()
    ax.plot(ma_main, color='#0d6efd', linewidth=2, label='Model Utama (Default)')

    if rewards_exp is not None:
        ma_exp = pd.Series(rewards_exp).rolling(window=window, min_periods=1).mean()
        ax.plot(ma_exp, color='#dc3545', linewidth=2, linestyle='--', label=exp_label)

    ax.set_title('Kurva Pembelajaran Q-Learning (Moving Average 100 Episode)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Rata-Rata Akumulasi Reward')
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend()
    return fig_to_base64(fig)


def plot_policy_heatmaps(env, q_table):
    """Membuat 2 peta kebijakan optimal: Fase 1 (Menuju Pick-up) & Fase 2 (Menuju Drop-off)."""
    action_symbols = {0: '↑', 1: '↓', 2: '←', 3: '→', 4: '★'}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))

    phases = [
        (0, "Fase 1: Mencari Paket (Has Package = 0)"),
        (1, "Fase 2: Mengantar Paket (Has Package = 1)")
    ]

    for idx, (has_pkg, title) in enumerate(phases):
        ax = axes[idx]
        policy_grid = np.zeros((5, 5), dtype=int)
        value_grid = np.zeros((5, 5))

        for r in range(5):
            for c in range(5):
                pos_idx = r * 5 + c
                # Ambil state dengan baterai cukup (bat_lvl = 1)
                state = (pos_idx * 4) + (has_pkg * 2) + 1
                best_act = int(np.argmax(q_table[state, :]))
                policy_grid[r, c] = best_act
                value_grid[r, c] = np.max(q_table[state, :])

        im = ax.imshow(value_grid, cmap='YlGnBu')
        ax.set_title(title, fontsize=10, fontweight='bold')

        for r in range(5):
            for c in range(5):
                pos = (r, c)
                if pos in env.obstacles:
                    label = "X"
                    color = "red"
                elif pos == env.pickup_pos and has_pkg == 0:
                    label = "P (★)"
                    color = "darkgreen"
                elif pos == env.dropoff_pos and has_pkg == 1:
                    label = "D (★)"
                    color = "darkblue"
                else:
                    label = action_symbols[policy_grid[r, c]]
                    color = "black"

                ax.text(c, r, label, ha='center', va='center', color=color, fontsize=13, fontweight='bold')

        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)

    plt.tight_layout()
    return fig_to_base64(fig)


# =====================================================================
# 4. ROUTING FLASK WEB APPLICATION
# =====================================================================
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/run_rl', methods=['POST'])
def run_rl():
    data = request.get_json()

    # Validasi dan parsing input hiperparameter dari web
    try:
        alpha = float(data.get('alpha', 0.8))
        gamma = float(data.get('gamma', 0.9))
        decay_rate = float(data.get('decay_rate', 0.002))
        episodes = int(data.get('episodes', 3000))
        exp_mode = data.get('exp_mode', 'gamma_low')  # 'gamma_low' atau 'alpha_low'

        # Batasi nilai agar aman dan tidak hang
        alpha = max(0.01, min(1.0, alpha))
        gamma = max(0.0, min(0.99, gamma))
        decay_rate = max(0.0001, min(0.1, decay_rate))
        episodes = max(200, min(10000, episodes))
    except (ValueError, TypeError):
        return jsonify({"status": "error", "message": "Input parameter tidak valid!"}), 400

    env = DeliveryGridEnv()

    # 1. Latih Model Utama
    q_table_main, rewards_main = train_q_learning(
        env, alpha=alpha, gamma=gamma, decay_rate=decay_rate, episodes=episodes
    )

    # 2. Latih Model Eksperimen Pembanding (Langkah 5)
    if exp_mode == 'gamma_low':
        _, rewards_exp = train_q_learning(
            env, alpha=alpha, gamma=0.1, decay_rate=decay_rate, episodes=episodes
        )
        exp_label = "Eksperimen Miopik (Gamma = 0.1)"
        exp_analysis = (
            f"Dengan Gamma rendah (0.1), agen bersifat miopik (rabun jauh) dan hanya mengejar reward instan "
            f"sehingga kesulitan merencanakan rute multi-langkah menuju Pick-up (+5) dan Drop-off (+20), "
            f"berbeda dengan model utama (Gamma = {gamma}) yang berhasil konvergen optimal."
        )
    else:
        _, rewards_exp = train_q_learning(
            env, alpha=0.05, gamma=gamma, decay_rate=decay_rate, episodes=episodes
        )
        exp_label = "Eksperimen Learning Rate Lambat (Alpha = 0.05)"
        exp_analysis = (
            f"Dengan Alpha sangat rendah (0.05), pembaruan nilai Q-Table berjalan sangat lambat sehingga "
            f"membutuhkan jauh lebih banyak episode untuk mencapai konvergensi dibandingkan model utama (Alpha = {alpha})."
        )

    # 3. Generate Visualisasi & Simulasi Rute
    learning_curve_b64 = plot_learning_curve(rewards_main, rewards_exp, exp_label)
    policy_heatmap_b64 = plot_policy_heatmaps(env, q_table_main)
    trajectory = simulate_optimal_route(env, q_table_main)

    # Ambil ringkasan Q-Table (12 state pertama yang memiliki nilai non-zero)
    q_sample = []
    for s in range(env.state_size):
        if np.any(q_table_main[s] != 0):
            pos, pkg, bat = env.decode_state(s)
            q_sample.append({
                "state_id": s,
                "desc": f"Pos {pos}, Paket={pkg}, Bat={bat}",
                "values": [round(float(v), 2) for v in q_table_main[s]],
                "best_action": ["Atas", "Bawah", "Kiri", "Kanan", "Ambil/Antar"][int(np.argmax(q_table_main[s]))]
            })
        if len(q_sample) >= 12:
            break

    avg_last_100 = round(float(np.mean(rewards_main[-100:])), 2)
    avg_exp_last_100 = round(float(np.mean(rewards_exp[-100:])), 2)

    return jsonify({
        "status": "success",
        "metrics": {
            "avg_reward_main": avg_last_100,
            "avg_reward_exp": avg_exp_last_100,
            "total_steps": len(trajectory) - 1,
            "final_reward": trajectory[-1]["total_reward"],
            "goal_reached": trajectory[-1]["total_reward"] > 0
        },
        "charts": {
            "learning_curve": learning_curve_b64,
            "policy_heatmap": policy_heatmap_b64
        },
        "trajectory": trajectory,
        "q_sample": q_sample,
        "exp_analysis": exp_analysis,
        "grid_config": {
            "start": list(env.start_pos),
            "pickup": list(env.pickup_pos),
            "dropoff": list(env.dropoff_pos),
            "obstacles": [list(o) for o in env.obstacles]
        }
    })


if __name__ == '__main__':
    app.run(debug=True)