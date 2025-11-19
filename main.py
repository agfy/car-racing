# save as server_tk.py (for example) and run: python server_tk.py
from flask import Flask, request, jsonify
import gymnasium as gym
import numpy as np
from collections import Counter
import threading
import queue

# ---------------- Matplotlib + TkAgg (must set backend BEFORE pyplot import) ----------------
import matplotlib
matplotlib.use("TkAgg")   # use TkAgg so that Tk mainloop is used
import matplotlib.pyplot as plt

# ---------------- App state ----------------
app = Flask(__name__)
envs = {}
scores = {}

samples = 3  # 96 -> 32 by majority voting

# GUI globals
fig = None
rgb_plot = None
mask_plot = None
gui_queue = queue.Queue()   # queue of (img32, mask32) to display

# ---------------- Image processing utilities ----------------
def downsample_obs(obs, samples):
    """Downsample a (96x96x3) image to (32x32x3) using majority voting across each block."""
    h, w, c = obs.shape
    new_h, new_w = h // samples, w // samples
    downsampled = np.zeros((new_h, new_w, c), dtype=np.uint8)

    for i in range(new_h):
        for j in range(new_w):
            block = obs[i * samples:(i + 1) * samples, j * samples:(j + 1) * samples]
            colors = block.reshape(-1, c)
            most_common = Counter(map(tuple, colors)).most_common(1)[0][0]
            downsampled[i, j] = most_common
    return downsampled

def gray_mask_from_rgb(img, gray_tol=12, green_margin=20, black_thresh=20):
    """
    Return boolean mask True=gray/near-gray, False=greenish or blackish.
    img expected shape (H, W, 3), dtype uint8 or similar.
    """
    imgf = img.astype(np.int16)  # avoid uint8 wrap in differences
    R, G, B = imgf[..., 0], imgf[..., 1], imgf[..., 2]

    gray_like = (np.abs(R - G) < gray_tol) & (np.abs(R - B) < gray_tol) & (np.abs(G - B) < gray_tol)
    black = (R < black_thresh) & (G < black_thresh) & (B < black_thresh)
    greenish = (G > R + green_margin) & (G > B + green_margin)

    mask = gray_like & ~greenish & ~black
    return mask.astype(bool)

def check_unclassified_colors(img, gray_tol=12, green_margin=20, black_thresh=20):
    """Print any unclassified colors (for debugging)."""
    imgf = img.astype(np.int16)
    R, G, B = imgf[..., 0], imgf[..., 1], imgf[..., 2]
    gray_like = (np.abs(R - G) < gray_tol) & (np.abs(R - B) < gray_tol) & (np.abs(G - B) < gray_tol)
    black = (R < black_thresh) & (G < black_thresh) & (B < black_thresh)
    greenish = (G > R + green_margin) & (G > B + green_margin)

    classified = gray_like | black | greenish
    unclassified = ~classified

    if unclassified.any():
        unclassified_pixels = img[unclassified]
        if unclassified_pixels.size:
            unq = np.unique(unclassified_pixels.reshape(-1, 3), axis=0)
            print("⚠️ Unclassified colors found:")
            for c in unq:
                print(tuple(c))
            return unq
    print("✅ All pixels classified.")
    return np.empty((0, 3), dtype=np.uint8)

# ---------------- GUI creation and update (Tk main thread) ----------------
def create_windows_global():
    """Create figure with two subplots (RGB, mask) and start the queue polling timer."""
    global fig, rgb_plot, mask_plot

    plt.ion()
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    ax_rgb, ax_mask = axes

    rgb_plot = ax_rgb.imshow(np.zeros((32, 32, 3), dtype=np.uint8))
    ax_rgb.set_title("RGB (32x32)")
    ax_rgb.axis("off")

    mask_plot = ax_mask.imshow(np.zeros((32, 32), dtype=np.uint8), cmap="gray", vmin=0, vmax=255)
    ax_mask.set_title("Mask (white=true)")
    ax_mask.axis("off")

    plt.tight_layout()
    plt.show(block=False)

    # start polling the queue using Tk after()
    start_queue_poller()
    print("✅ Tk windows created and queue poller started.")

def start_queue_poller(interval_ms=50):
    """Poll the gui_queue every interval_ms milliseconds and update the images if present."""
    manager = fig.canvas.manager
    # manager.window is the Tk root window

    def poll():
        updated = False
        while not gui_queue.empty():
            try:
                img32, mask32 = gui_queue.get_nowait()
            except queue.Empty:
                break
            # ensure shapes/dtypes are correct
            img32 = img32.astype(np.uint8)
            mask32 = mask32.astype(np.uint8) * 255
            rgb_plot.set_data(img32)
            mask_plot.set_data(mask32)
            updated = True

        if updated:
            # draw_idle is fine:
            fig.canvas.draw_idle()
        # schedule next poll
        try:
            manager.window.after(interval_ms, poll)
        except Exception:
            # window might be closed; ignore
            pass

    # first call
    manager.window.after(interval_ms, poll)

def enqueue_gui_update(img32, mask_bool):
    """
    Called from Flask thread: push data to gui_queue.
    img32: (32,32,3) uint8
    mask_bool: (32,32) bool or 0/1
    """
    # copy to avoid sharing memory from gym arrays
    gui_queue.put((np.array(img32, copy=True), np.array(mask_bool, copy=True)))

# ---------------- Flask endpoints ----------------
@app.route("/reset", methods=["POST"])
def reset():
    env_id = request.json.get("env", 0)
    try:
        if env_id not in envs:
            envs[env_id] = gym.make("CarRacing-v3", render_mode="rgb_array", domain_randomize=False)
        obs, _ = envs[env_id].reset()
        obs32 = downsample_obs(obs, samples)
        mask = gray_mask_from_rgb(obs32)
        check_unclassified_colors(obs32)
        scores[env_id] = 0

        enqueue_gui_update(obs32, mask)
        return jsonify({"obs": mask.tolist()})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/step", methods=["POST"])
def step():
    env_id = request.json["env"]
    action = np.array(request.json["action"], dtype=np.float32)
    try:
        obs, reward, terminated, truncated, _ = envs[env_id].step(action)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    obs32 = downsample_obs(obs, samples)
    mask = gray_mask_from_rgb(obs32)
    check_unclassified_colors(obs32)

    enqueue_gui_update(obs32, mask)

    scores[env_id] += float(reward)
    done = bool(terminated or truncated)
    return jsonify({"obs": mask.tolist(), "reward": float(reward), "done": done})

@app.route("/observation", methods=["GET"])
def observation():
    env_id = int(request.args.get("env", 0))
    try:
        obs = envs[env_id].render()
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    obs32 = downsample_obs(obs, samples)
    return jsonify({"obs": obs32.tolist()})

@app.route("/score", methods=["GET"])
def score():
    env_id = int(request.args.get("env", 0))
    return jsonify({"score": scores.get(env_id, 0)})

@app.route("/stop", methods=["POST"])
def stop():
    env_id = request.json["env"]
    if env_id in envs:
        try:
            envs[env_id].close()
        except Exception:
            pass
        del envs[env_id]
        if env_id in scores:
            del scores[env_id]
    return jsonify({"status": "stopped"})

# ---------------- Main: create GUI, start Flask in thread, run Tk mainloop ----------------
def run_flask_in_thread():
    # use_reloader=False to avoid double-starting
    app.run(host="0.0.0.0", port=5001, use_reloader=False)

if __name__ == "__main__":
    # 1) Create the Tk windows (main thread)
    create_windows_global()

    # 2) Start Flask in the background thread
    flask_thread = threading.Thread(target=run_flask_in_thread, daemon=True)
    flask_thread.start()
    print("✅ Flask started in background thread on port 5001")

    # 3) Start Tk main loop by calling plt.show() (this blocks main thread)
    #    The queue poller uses manager.window.after to run in the main Tk loop.
    try:
        plt.show(block=True)  # blocks and runs the Tk mainloop; GUI responsive; Flask runs in background
    except KeyboardInterrupt:
        print("Shutting down.")
