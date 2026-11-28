from datetime import datetime
import os
import select
import struct
import subprocess
import sys
import time
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.abspath(os.path.join(CURRENT_DIR, '..', 'outputs'))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if OUTPUTS_DIR not in sys.path:
    sys.path.insert(0, OUTPUTS_DIR)

from model_math import FusedEnsemblePredictor

# Основные параметры
FEEDBACK_MODE        = False  # False: рабочий режим; True: разметка Vol Down (TP) / Vol Up (FP) + 500 кадров
CONF_THRESHOLD       = 0.84   # порог срабатывания для классов 1..4

# Сбор пограничных окон [MINING_LOW_THR, CONF_THRESHOLD)
# При включении порог Early Exit снижается до MINING_LOW_THR
SHADOW_MINING        = False
MINING_LOW_THR       = 0.45
MINING_SETTLE_SEC    = 1.5    # задержка перед сохранением, чтобы не писать начало реального жеста
MINING_POST_TRIG_SEC = 2.5    # пауза после срабатывания, чтобы не захватывать хвост жеста
MINING_COOLDOWN_SEC  = 3.0
MINING_MAX_FILES     = 300
SHOW_MINED_LOG       = True

# Служебные настройки
SHOW_REJECTED_GATE   = False
CHECK_SCREEN_AWAKE   = True
COOLDOWN_SEC         = 1.5
FEEDBACK_TIMEOUT_SEC = 30.0
CAPTURE_WAIT_MAX_SEC = 2.5

WEIGHTS_PATH   = os.path.join(OUTPUTS_DIR, 'ens3_v7', 'edge_cnn_v7_ens3_fused.npz')
BIN_PATH       = os.path.abspath(os.path.join(CURRENT_DIR, '..', 'daemon', 'sensor_daemon'))
SAVE_DIR       = os.path.abspath(os.path.join(CURRENT_DIR, '..', 'datasets', 'phone_logs'))
BORDERLINE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, '..', 'datasets', 'borderline_logs'))

PKT_MAGIC   = 0x45444745
MSG_WINDOW  = 1
MSG_CAPTURE = 2
MSG_BUTTON  = 3
WIN_LEN     = 300

SAMPLE_DTYPE = np.dtype([('ts_us', '<i8'), ('vals', '<f4', (6,))])
assert SAMPLE_DTYPE.itemsize == 32

C_BOLD   = '\033[1m'
C_GREEN  = '\033[92m'
C_CYAN   = '\033[96m'
C_RED    = '\033[91m'
C_YELLOW = '\033[93m'
C_GRAY   = '\033[90m'
C_RESET  = '\033[0m'


def is_screen_awake() -> bool:
    if not CHECK_SCREEN_AWAKE:
        return True
    try:
        out = subprocess.check_output(
            ['su', '-c', 'dumpsys power | grep mWakefulness'],
            timeout=1.0
        ).decode()
        return 'Awake' in out
    except Exception:
        return True


def calc_imu_stats(ts_us: np.ndarray) -> tuple[float, float]:
    if len(ts_us) < 2:
        return 0.0, 0.0
    dt = np.diff(ts_us)
    dt = dt[dt > 0]
    if len(dt) == 0:
        return 0.0, 0.0
    hz = float(1e6 / np.median(dt))
    max_gap_ms = float(dt.max() / 1000.0)
    return hz, max_gap_ms


def send_macrodroid_intent(cls_id: int, conf: float):
    subprocess.Popen(
        [
            'am', 'broadcast', '--receiver-foreground',
            '-a', 'edge.gesture.DETECTED',
            '-p', 'com.arlosoft.macrodroid',
            '--es', 'name', str(cls_id),
            '--ei', 'cls_id', str(cls_id),
            '--ef', 'conf', f"{conf:.4f}",
            '--ez', 'feedback', 'true' if FEEDBACK_MODE else 'false',
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )


def print_trigger_card(cls_id: int, conf: float, probs: np.ndarray, n_ran: int, n_total: int,
                       inf_ms: float, amp50: float, gyr_ene: float, hz: float, gap_ms: float):
    t_str = datetime.now().strftime('%H:%M:%S.%f')[:-3]
    hz_col = C_GREEN if (185.0 <= hz <= 215.0 and gap_ms < 35.0) else C_YELLOW
    bar_w = 18

    print(f"\n{C_CYAN}{'=' * 46}{C_RESET}")
    print(f"{C_GRAY}[{t_str}]{C_RESET} {C_GREEN}{C_BOLD}CLASS {cls_id}{C_RESET}   "
          f"Conf: {C_BOLD}{conf*100:5.1f}%{C_RESET} ({n_ran}/{n_total})")
    print(f"Inf: {C_BOLD}{inf_ms:4.1f} ms{C_RESET} | "
          f"IMU: {hz_col}{hz:5.1f} Hz (gap {gap_ms:2.0f} ms){C_RESET}")
    print(f"Gate: Amp50={amp50:4.1f} | GyrE={gyr_ene:.2f} | Thr={CONF_THRESHOLD:.2f}")
    print(f"{C_GRAY}{'-' * 46}{C_RESET}")

    for c_i, p in enumerate(probs):
        filled = int(round(float(p) * bar_w))
        bar = '#' * filled + '.' * (bar_w - filled)
        tag = f" {c_i} (BG)" if c_i == 0 else f" {c_i}     "
        if c_i == cls_id:
            print(f"{C_GREEN}{C_BOLD}{tag} [{bar}] {p*100:5.1f}% <{C_RESET}")
        elif float(p) >= 0.10:
            print(f"{C_YELLOW}{tag} [{bar}] {p*100:5.1f}%{C_RESET}")
        else:
            print(f"{C_GRAY}{tag} [{bar}] {p*100:5.1f}%{C_RESET}")

    print(f"{C_CYAN}{'=' * 46}{C_RESET}")


def save_feedback_npz(ev: dict, is_tp: bool) -> str:
    if ev['cap_data'] is not None:
        data = ev['cap_data']
        ts_us = ev['cap_ts_us']
        trigger_idx = WIN_LEN
    else:
        data = ev['win_data']
        ts_us = ev['win_ts_us']
        trigger_idx = len(data)

    hz, _ = calc_imu_stats(ts_us)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    tag = 'TP' if is_tp else 'FP'
    fname = f"{tag}_cls{ev['cls_id']}_{len(data)}pt_{stamp}.npz"
    fpath = os.path.join(SAVE_DIR, fname)

    np.savez_compressed(
        fpath,
        data=data.astype(np.float32),
        ts_us=ts_us.astype(np.int64),
        trigger_idx=np.int32(trigger_idx),
        cls=np.int32(ev['cls_id']),
        is_tp=np.bool_(is_tp),
        needs_review=np.bool_(False),
        source='feedback',
        conf=np.float32(ev['conf']),
        probs=ev['probs'].astype(np.float32),
        threshold=np.float32(CONF_THRESHOLD),
        amp50=np.float32(ev['amp50']),
        gyr_ene=np.float32(ev['gyr_ene']),
        hz=np.float32(hz),
    )
    return fname


def save_borderline_npz(ev: dict) -> str:
    data = ev['win_data']
    ts_us = ev['win_ts_us']
    hz, _ = calc_imu_stats(ts_us)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    pct = int(round(ev['conf'] * 100.0))
    fname = f"MINE_cls{ev['cls_id']}_p{pct:02d}_{stamp}.npz"
    fpath = os.path.join(BORDERLINE_DIR, fname)

    np.savez_compressed(
        fpath,
        data=data.astype(np.float32),
        ts_us=ts_us.astype(np.int64),
        trigger_idx=np.int32(len(data)),
        cls=np.int32(ev['cls_id']),
        is_tp=np.bool_(False),
        needs_review=np.bool_(True),
        source='borderline_mine',
        conf=np.float32(ev['conf']),
        probs=ev['probs'].astype(np.float32),
        threshold=np.float32(CONF_THRESHOLD),
        mining_low_thr=np.float32(MINING_LOW_THR),
        amp50=np.float32(ev['amp50']),
        gyr_ene=np.float32(ev['gyr_ene']),
        hz=np.float32(hz),
    )
    return fname


def read_exact_fd(fd: int, n_bytes: int) -> bytes | None:
    chunks = []
    remaining = n_bytes
    while remaining > 0:
        chunk = os.read(fd, remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b''.join(chunks)


def main():
    if FEEDBACK_MODE:
        os.makedirs(SAVE_DIR, exist_ok=True)
    if SHADOW_MINING:
        os.makedirs(BORDERLINE_DIR, exist_ok=True)

    ee_target = min(CONF_THRESHOLD, MINING_LOW_THR) if SHADOW_MINING else CONF_THRESHOLD
    try:
        predictor = FusedEnsemblePredictor(
            WEIGHTS_PATH,
            threshold=CONF_THRESHOLD,
            early_exit_threshold=ee_target,
        )
    except Exception as e:
        print(f"{C_RED}[ERR] Failed to load weights {WEIGHTS_PATH}: {e}{C_RESET}")
        sys.exit(1)

    mined_dir_count = (
        len([f for f in os.listdir(BORDERLINE_DIR) if f.endswith('.npz')])
        if SHADOW_MINING else 0
    )

    mode_str = f"{C_YELLOW}FEEDBACK (500pt + Vol Down/Up){C_RESET}" if FEEDBACK_MODE else f"{C_GREEN}WORK{C_RESET}"
    mine_str = (
        f"{C_CYAN}ON [{MINING_LOW_THR:.2f}..{CONF_THRESHOLD:.2f}) | "
        f"{mined_dir_count}/{MINING_MAX_FILES}{C_RESET}"
        if SHADOW_MINING else f"{C_GRAY}OFF{C_RESET}"
    )

    print(f"\n{C_BOLD}=== EDGE GESTURE (C-GATE + 3x v7) ==={C_RESET}")
    print(f"Mode:      {mode_str}")
    print(f"Threshold: {C_BOLD}{CONF_THRESHOLD:.2f}{C_RESET} | "
          f"EarlyExit: m1<{predictor.ee_step1:.2f}, m1+m2<{predictor.ee_step2:.2f}")
    print(f"Mining:    {mine_str}")
    if FEEDBACK_MODE:
        print(f"FB dir:    {SAVE_DIR}")
    if SHADOW_MINING:
        print(f"Mine dir:  {BORDERLINE_DIR}")
    print(f"{C_GRAY}Waiting for C-gate (Amp50>=7.0, GyrE>=0.50)...{C_RESET}\n")

    subprocess.Popen(['termux-wake-lock'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    cmd = f"{BIN_PATH} {'1' if FEEDBACK_MODE else '0'}"
    p = subprocess.Popen(
        ['su', '-c', cmd],
        stdin=subprocess.PIPE if FEEDBACK_MODE else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        bufsize=0,
    )
    out_fd = p.stdout.fileno()
    in_fd  = p.stdin.fileno() if (FEEDBACK_MODE and p.stdin is not None) else None

    last_trigger_ts = 0.0
    last_mined_ts   = 0.0
    pending         = None
    pending_mine    = None

    def finalize_pending(is_tp: bool):
        nonlocal pending, last_trigger_ts
        fn = save_feedback_npz(pending, is_tp)
        n_pts = len(pending['cap_data']) if pending['cap_data'] is not None else len(pending['win_data'])
        t_str = datetime.now().strftime('%H:%M:%S')
        if is_tp:
            print(f"[{t_str}] {C_GREEN}[TP] saved ({n_pts} pt): {fn}{C_RESET}")
        else:
            print(f"[{t_str}] {C_RED}[FP] saved ({n_pts} pt): {fn}{C_RESET}")
        pending = None
        last_trigger_ts = time.monotonic()

    def flush_pending_mine(now_ts: float):
        nonlocal pending_mine, last_mined_ts, mined_dir_count
        ev = pending_mine
        pending_mine = None
        if ev is None:
            return
        if pending is not None or (now_ts - last_trigger_ts) < MINING_POST_TRIG_SEC:
            return
        if mined_dir_count >= MINING_MAX_FILES:
            return
        if not is_screen_awake():
            return

        fn = save_borderline_npz(ev)
        mined_dir_count += 1
        last_mined_ts = now_ts
        if SHOW_MINED_LOG:
            t_str = datetime.now().strftime('%H:%M:%S')
            print(
                f"{C_GRAY}[{t_str}] [MINE] cls {ev['cls_id']} ({ev['conf']*100:4.1f}%) | "
                f"Amp50={ev['amp50']:4.1f} GyrE={ev['gyr_ene']:.2f} | "
                f"{mined_dir_count}/{MINING_MAX_FILES} -> {fn}{C_RESET}"
            )

    try:
        while True:
            now = time.monotonic()

            if pending is not None:
                if pending['user_is_tp'] is not None and (now - pending['t0']) >= CAPTURE_WAIT_MAX_SEC:
                    print(f"{C_YELLOW}[WARN] 500pt tail timeout, saving 300pt window.{C_RESET}")
                    finalize_pending(pending['user_is_tp'])
                elif now >= pending['deadline']:
                    print(f"{C_GRAY}[{datetime.now().strftime('%H:%M:%S')}] Feedback timeout ({FEEDBACK_TIMEOUT_SEC:.0f}s).{C_RESET}")
                    pending = None
                    last_trigger_ts = now

            if pending_mine is not None and now >= pending_mine['deadline']:
                flush_pending_mine(now)

            ready, _, _ = select.select([out_fd], [], [], 0.25)
            if not ready:
                continue

            hdr_raw = read_exact_fd(out_fd, 12)
            if hdr_raw is None:
                print(f"{C_RED}[ERR] sensor_daemon exited.{C_RESET}")
                break

            magic, msg_type, payload_size = struct.unpack('<III', hdr_raw)
            if magic != PKT_MAGIC:
                print(f"{C_RED}[ERR] Binary stream desync (magic={hex(magic)}).{C_RESET}")
                break

            payload = read_exact_fd(out_fd, payload_size) if payload_size > 0 else b''
            if payload is None:
                print(f"{C_RED}[ERR] Truncated packet from sensor_daemon.{C_RESET}")
                break

            now = time.monotonic()

            if msg_type == MSG_BUTTON and pending is not None:
                btn_code = struct.unpack('<I', payload)[0]
                is_tp = (btn_code == 1)
                if pending['cap_data'] is not None or (now - pending['t0']) >= CAPTURE_WAIT_MAX_SEC:
                    finalize_pending(is_tp)
                else:
                    pending['user_is_tp'] = is_tp
                    print(f"{C_GRAY}  button={'TP' if is_tp else 'FP'}, waiting for 500pt tail...{C_RESET}")
                continue

            if msg_type == MSG_CAPTURE and pending is not None:
                arr = np.frombuffer(payload, dtype=SAMPLE_DTYPE)
                pending['cap_ts_us'] = arr['ts_us'].copy()
                pending['cap_data']  = arr['vals'].copy()
                if pending['user_is_tp'] is not None:
                    finalize_pending(pending['user_is_tp'])
                else:
                    print(f"{C_GRAY}  captured {len(arr)} pt. Press Vol Down (TP) or Vol Up (FP)...{C_RESET}")
                continue

            if msg_type == MSG_WINDOW:
                if pending is not None or (now - last_trigger_ts) < COOLDOWN_SEC:
                    continue

                amp50, gyr_ene = struct.unpack_from('<ff', payload, 0)
                samples = np.frombuffer(payload, dtype=SAMPLE_DTYPE, offset=8)
                ts_us = samples['ts_us'].copy()
                win_300 = samples['vals'].copy()

                t0 = time.perf_counter()
                cls_id, conf, probs, n_ran = predictor.predict_window(win_300, use_early_exit=True)
                inf_ms = (time.perf_counter() - t0) * 1000.0

                if cls_id != 0 and conf >= CONF_THRESHOLD:
                    # Отменяем отложенный майнинг, если окно переросло в подтверждённый жест
                    pending_mine = None
                    if not is_screen_awake():
                        continue

                    hz, gap_ms = calc_imu_stats(ts_us)
                    print_trigger_card(cls_id, conf, probs, n_ran, predictor.n_models, inf_ms, amp50, gyr_ene, hz, gap_ms)
                    send_macrodroid_intent(cls_id, conf)
                    last_trigger_ts = now

                    if FEEDBACK_MODE:
                        if in_fd is not None:
                            try:
                                os.write(in_fd, b'C')
                            except OSError:
                                pass
                        pending = {
                            'cls_id': cls_id,
                            'conf': conf,
                            'probs': probs,
                            'amp50': amp50,
                            'gyr_ene': gyr_ene,
                            'win_data': win_300,
                            'win_ts_us': ts_us,
                            'cap_data': None,
                            'cap_ts_us': None,
                            'user_is_tp': None,
                            't0': now,
                            'deadline': now + FEEDBACK_TIMEOUT_SEC,
                        }
                    continue

                if (
                    SHADOW_MINING
                    and n_ran == predictor.n_models
                    and mined_dir_count < MINING_MAX_FILES
                    and (now - last_trigger_ts) >= MINING_POST_TRIG_SEC
                    and (now - last_mined_ts) >= MINING_COOLDOWN_SEC
                ):
                    best_g_cls  = int(np.argmax(probs[1:])) + 1
                    best_g_conf = float(probs[best_g_cls])

                    if MINING_LOW_THR <= best_g_conf < CONF_THRESHOLD:
                        if pending_mine is None:
                            pending_mine = {
                                'cls_id': best_g_cls,
                                'conf': best_g_conf,
                                'probs': probs.copy(),
                                'amp50': amp50,
                                'gyr_ene': gyr_ene,
                                'win_data': win_300,
                                'win_ts_us': ts_us,
                                'deadline': now + MINING_SETTLE_SEC,
                            }
                        elif best_g_conf > pending_mine['conf']:
                            # В рамках одного движения оставляем только пиковое окно
                            pending_mine.update({
                                'cls_id': best_g_cls,
                                'conf': best_g_conf,
                                'probs': probs.copy(),
                                'amp50': amp50,
                                'gyr_ene': gyr_ene,
                                'win_data': win_300,
                                'win_ts_us': ts_us,
                            })

                if SHOW_REJECTED_GATE:
                    t_str = datetime.now().strftime('%H:%M:%S')
                    p_str = " ".join(f"{i}:{probs[i]:.2f}" for i in range(len(probs)))
                    print(f"{C_GRAY}[{t_str}] BG ({n_ran}/{predictor.n_models}) {inf_ms:4.1f}ms | {p_str}{C_RESET}")

    except KeyboardInterrupt:
        print(f"\n{C_RED}[EXIT] Stopping...{C_RESET}")
    finally:
        p.terminate()
        subprocess.run(['su', '-c', 'killall sensor_daemon'], capture_output=True)
        subprocess.Popen(['termux-wake-unlock'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    main()