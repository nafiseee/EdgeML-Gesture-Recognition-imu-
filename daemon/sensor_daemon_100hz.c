#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <poll.h>
#include <linux/input.h>
#include <android/sensor.h>
#include <android/looper.h>

#define SAMPLE_PERIOD_US 10000  // целевой период 100 Гц (10 000 мкс)
#define SAVE_LEN        250     // 2.5 сек @ 100 Гц (150 окно + 100 дозапись после триггера)
#define WIN_LEN         150     // 1.5 сек (окно инференса)
#define POST_LEN        100     // 1.0 сек дозаписи после команды 'C'
#define STRIDE          25      // 0.25 сек шаг проверки гейта (Amp25)

#define AMP_THRESHOLD   7.0f
#define GYR_ENE_THR     0.50f
#define DEAD_VAR_THR    1e-4f

#define PKT_MAGIC       0x45444745u  // "EDGE"
#define MSG_WINDOW      1u
#define MSG_CAPTURE     2u
#define MSG_BUTTON      3u

typedef struct {
    uint32_t magic;
    uint32_t type;
    uint32_t size;
} MsgHeader;

typedef struct {
    int64_t ts_us;
    float ax, ay, az;
    float gx, gy, gz;
} Sample;

typedef struct {
    float amp_fresh;
    float gyr_ene;
    Sample samples[WIN_LEN];
} WindowPayload;

_Static_assert(sizeof(MsgHeader) == 12, "MsgHeader must be 12 bytes");
_Static_assert(sizeof(Sample) == 32, "Sample must be 32 bytes (no padding)");
_Static_assert(sizeof(WindowPayload) == 8 + WIN_LEN * 32, "WindowPayload padding mismatch");

static Sample ring[SAVE_LEN];
static int ring_count = 0;
static int ring_head  = 0;
static int since_gate = 0;

static pthread_mutex_t out_mtx = PTHREAD_MUTEX_INITIALIZER;

static int stdout_broken(void) {
    struct pollfd pfd = { .fd = STDOUT_FILENO, .events = 0, .revents = 0 };
    if (poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        return 1;
    }
    return 0;
}

static void send_packet(uint32_t type, const void* payload, uint32_t size) {
    MsgHeader hdr = { PKT_MAGIC, type, size };
    pthread_mutex_lock(&out_mtx);
    size_t ok = fwrite(&hdr, sizeof(hdr), 1, stdout);
    if (ok == 1 && size > 0 && payload != NULL) {
        if (fwrite(payload, 1, size, stdout) != size) ok = 0;
    }
    if (ok == 1 && fflush(stdout) != 0) ok = 0;
    pthread_mutex_unlock(&out_mtx);
    if (!ok) {
        _exit(0); // Python закрыл пайп — выходим без зомби
    }
}

static void ring_push(const Sample* s) {
    ring[ring_head] = *s;
    ring_head = (ring_head + 1) % SAVE_LEN;
    if (ring_count < SAVE_LEN) {
        ring_count++;
    }
}

static int check_gate(float* out_amp, float* out_gyr_ene) {
    if (ring_count < WIN_LEN) return 0;

    // 1. Размах акселерометра по последним STRIDE (25) точкам = 0.25 с
    float min_a[3] = {1e30f, 1e30f, 1e30f};
    float max_a[3] = {-1e30f, -1e30f, -1e30f};
    for (int k = 1; k <= STRIDE; k++) {
        int pos = (ring_head - k + SAVE_LEN) % SAVE_LEN;
        float a[3] = {ring[pos].ax, ring[pos].ay, ring[pos].az};
        for (int c = 0; c < 3; c++) {
            if (a[c] < min_a[c]) min_a[c] = a[c];
            if (a[c] > max_a[c]) max_a[c] = a[c];
        }
    }
    float amp_fresh = max_a[0] - min_a[0];
    if (max_a[1] - min_a[1] > amp_fresh) amp_fresh = max_a[1] - min_a[1];
    if (max_a[2] - min_a[2] > amp_fresh) amp_fresh = max_a[2] - min_a[2];
    *out_amp = amp_fresh;
    if (amp_fresh < AMP_THRESHOLD) return 0;

    // 2. Живость сенсоров и gyr_energy по окну WIN_LEN (150)
    double sum_a[3] = {0}, sum_a2[3] = {0};
    double sum_g[3] = {0}, sum_g2[3] = {0};
    double sum_gn = 0.0, sum_gn2 = 0.0;

    for (int k = 1; k <= WIN_LEN; k++) {
        int pos = (ring_head - k + SAVE_LEN) % SAVE_LEN;
        double a[3] = {ring[pos].ax, ring[pos].ay, ring[pos].az};
        double g[3] = {ring[pos].gx, ring[pos].gy, ring[pos].gz};
        for (int c = 0; c < 3; c++) {
            sum_a[c]  += a[c];
            sum_a2[c] += a[c] * a[c];
            sum_g[c]  += g[c];
            sum_g2[c] += g[c] * g[c];
        }
        double gn = sqrt(g[0]*g[0] + g[1]*g[1] + g[2]*g[2]);
        sum_gn  += gn;
        sum_gn2 += gn * gn;
    }

    double acc_var = 0.0, gyr_var = 0.0;
    for (int c = 0; c < 3; c++) {
        double ma = sum_a[c] / WIN_LEN;
        double mg = sum_g[c] / WIN_LEN;
        double va = sum_a2[c] / WIN_LEN - ma * ma;
        double vg = sum_g2[c] / WIN_LEN - mg * mg;
        if (va > 0.0) acc_var += va;
        if (vg > 0.0) gyr_var += vg;
    }
    if ((acc_var / 3.0) < DEAD_VAR_THR || (gyr_var / 3.0) < DEAD_VAR_THR) {
        return 0;
    }

    double mgn = sum_gn / WIN_LEN;
    double vgn = sum_gn2 / WIN_LEN - mgn * mgn;
    if (vgn < 0.0) vgn = 0.0;
    float gyr_ene = log1pf((float)sqrt(vgn));
    *out_gyr_ene = gyr_ene;

    return (gyr_ene >= GYR_ENE_THR) ? 1 : 0;
}

static void emit_window(float amp_fresh, float gyr_ene) {
    WindowPayload wp;
    wp.amp_fresh = amp_fresh;
    wp.gyr_ene = gyr_ene;
    int start = (ring_head - WIN_LEN + SAVE_LEN) % SAVE_LEN;
    for (int i = 0; i < WIN_LEN; i++) {
        wp.samples[i] = ring[(start + i) % SAVE_LEN];
    }
    send_packet(MSG_WINDOW, &wp, (uint32_t)sizeof(wp));
}

static void emit_capture(void) {
    Sample cap[SAVE_LEN];
    int n = ring_count;
    int start = (ring_head - n + SAVE_LEN) % SAVE_LEN;
    for (int i = 0; i < n; i++) {
        cap[i] = ring[(start + i) % SAVE_LEN];
    }
    send_packet(MSG_CAPTURE, cap, (uint32_t)(n * sizeof(Sample)));
}

static void* input_thread_func(void* arg) {
    (void)arg;
    struct pollfd fds[24];
    int num_fds = 0;
    char path[64];

    for (int i = 0; i < 24; i++) {
        snprintf(path, sizeof(path), "/dev/input/event%d", i);
        int fd = open(path, O_RDONLY | O_NONBLOCK);
        if (fd >= 0) {
            fds[num_fds].fd = fd;
            fds[num_fds].events = POLLIN;
            num_fds++;
        }
    }
    if (num_fds == 0) return NULL;

    struct input_event ev;
    while (1) {
        if (poll(fds, num_fds, 1000) > 0) {
            for (int i = 0; i < num_fds; i++) {
                if (fds[i].revents & POLLIN) {
                    while (read(fds[i].fd, &ev, sizeof(ev)) > 0) {
                        if (ev.type == EV_KEY && ev.value == 1) {
                            if (ev.code == KEY_VOLUMEUP) {
                                uint32_t code = 0u; // UNDO / FALSE POSITIVE
                                send_packet(MSG_BUTTON, &code, sizeof(code));
                            } else if (ev.code == KEY_VOLUMEDOWN) {
                                uint32_t code = 1u; // TRUE POSITIVE
                                send_packet(MSG_BUTTON, &code, sizeof(code));
                            }
                        }
                    }
                }
            }
        }
    }
    return NULL;
}

int main(int argc, char** argv) {
    int feedback_enabled = (argc > 1 && atoi(argv[1]) != 0) ? 1 : 0;

    ASensorManager* sm = ASensorManager_getInstance();
    if (!sm) return 1;

    const ASensor* accel = ASensorManager_getDefaultSensor(sm, ASENSOR_TYPE_ACCELEROMETER);
    const ASensor* gyro  = ASensorManager_getDefaultSensor(sm, ASENSOR_TYPE_GYROSCOPE);
    if (!accel || !gyro) {
        fprintf(stderr, "[daemon 100Hz] ERR: accel=%p gyro=%p (нет физического датчика!)\n",
                (const void*)accel, (const void*)gyro);
        return 1;
    }

    if (feedback_enabled) {
        int flags = fcntl(STDIN_FILENO, F_GETFL, 0);
        if (flags >= 0) {
            fcntl(STDIN_FILENO, F_SETFL, flags | O_NONBLOCK);
        }
        pthread_t tid;
        pthread_create(&tid, NULL, input_thread_func, NULL);
    }

    ALooper* looper = ALooper_prepare(ALOOPER_PREPARE_ALLOW_NON_CALLBACKS);
    ASensorEventQueue* queue = ASensorManager_createEventQueue(sm, looper, 1, NULL, NULL);

    ASensorEventQueue_enableSensor(queue, accel);
    ASensorEventQueue_enableSensor(queue, gyro);
    ASensorEventQueue_setEventRate(queue, accel, SAMPLE_PERIOD_US);
    ASensorEventQueue_setEventRate(queue, gyro,  SAMPLE_PERIOD_US);

    float last_gx = 0.0f, last_gy = 0.0f, last_gz = 0.0f;
    int capture_countdown = -1;

    // Адаптивный делитель: ~100-104 Гц идут 1-в-1 без пилы,
    // навязанные Android >= 140 Гц усредняются целыми пачками (2x для 200 Гц, 4x для 400 Гц).
    int64_t prev_raw_ts = 0;
    double ema_dt_us = (double)SAMPLE_PERIOD_US;
    double acc_sx = 0.0, acc_sy = 0.0, acc_sz = 0.0;
    double gyr_sx = 0.0, gyr_sy = 0.0, gyr_sz = 0.0;
    int acc_cnt = 0;

    int64_t stat_t0 = 0;
    int stat_acc = 0, stat_gyr = 0, stat_out = 0, stat_printed = 0;

    while (1) {
        int ident, events;
        void* data;
        while ((ident = ALooper_pollOnce(1000, NULL, &events, &data)) >= 0) {
            if (ident == 1) {
                ASensorEvent event;
                while (ASensorEventQueue_getEvents(queue, &event, 1) > 0) {
                    if (event.type == ASENSOR_TYPE_GYROSCOPE) {
                        last_gx = event.data[0];
                        last_gy = event.data[1];
                        last_gz = event.data[2];
                        if (stat_t0 != 0) stat_gyr++;
                    } else if (event.type == ASENSOR_TYPE_ACCELEROMETER) {
                        int64_t ts_us = (int64_t)(event.timestamp / 1000LL);
                        if (stat_t0 == 0) stat_t0 = ts_us;
                        stat_acc++;

                        int64_t dt_us = (prev_raw_ts > 0) ? (ts_us - prev_raw_ts) : SAMPLE_PERIOD_US;
                        prev_raw_ts = ts_us;
                        if (dt_us > 100 && dt_us < 100000) {
                            ema_dt_us = 0.85 * ema_dt_us + 0.15 * (double)dt_us;
                        } else if (dt_us >= 100000) {
                            acc_sx = acc_sy = acc_sz = 0.0;
                            gyr_sx = gyr_sy = gyr_sz = 0.0;
                            acc_cnt = 0;
                        }

                        int decim = 1;
                        if (ema_dt_us < 7200.0) {
                            decim = (int)llround((double)SAMPLE_PERIOD_US / ema_dt_us);
                            if (decim < 2) decim = 2;
                            if (decim > 8) decim = 8;
                        }

                        acc_sx += event.data[0];
                        acc_sy += event.data[1];
                        acc_sz += event.data[2];
                        gyr_sx += last_gx;
                        gyr_sy += last_gy;
                        gyr_sz += last_gz;
                        acc_cnt++;

                        if (acc_cnt < decim) {
                            continue;
                        }

                        Sample s = {
                            .ts_us = ts_us,
                            .ax = (float)(acc_sx / acc_cnt),
                            .ay = (float)(acc_sy / acc_cnt),
                            .az = (float)(acc_sz / acc_cnt),
                            .gx = (float)(gyr_sx / acc_cnt),
                            .gy = (float)(gyr_sy / acc_cnt),
                            .gz = (float)(gyr_sz / acc_cnt)
                        };
                        acc_sx = acc_sy = acc_sz = 0.0;
                        gyr_sx = gyr_sy = gyr_sz = 0.0;
                        acc_cnt = 0;

                        stat_out++;
                        if (!stat_printed && stat_out == 101) {
                            double sec = (double)(ts_us - stat_t0) / 1e6;
                            if (sec > 0.0) {
                                fprintf(stderr,
                                    "[daemon 100Hz] raw_acc=%.1f Hz | raw_gyr=%.1f Hz | decim=%d -> out=%.1f Hz\n",
                                    (double)(stat_acc - 1) / sec,
                                    (double)stat_gyr / sec,
                                    decim,
                                    (double)(stat_out - 1) / sec);
                            }
                            stat_printed = 1;
                        }

                        if ((stat_out & 63) == 0 && stdout_broken()) {
                            return 0;
                        }

                        ring_push(&s);

                        if (feedback_enabled) {
                            char cmd;
                            while (read(STDIN_FILENO, &cmd, 1) > 0) {
                                if (cmd == 'C' && capture_countdown < 0) {
                                    capture_countdown = POST_LEN;
                                }
                            }
                            if (capture_countdown > 0) {
                                capture_countdown--;
                                if (capture_countdown == 0) {
                                    emit_capture();
                                    capture_countdown = -1;
                                }
                            }
                        }

                        since_gate++;
                        if (since_gate >= STRIDE) {
                            since_gate = 0;
                            float amp_fresh = 0.0f, gyr_ene = 0.0f;
                            if (check_gate(&amp_fresh, &gyr_ene)) {
                                emit_window(amp_fresh, gyr_ene);
                            }
                        }
                    }
                }
            }
        }
        if (stdout_broken()) {
            return 0;
        }
    }
    return 0;
}