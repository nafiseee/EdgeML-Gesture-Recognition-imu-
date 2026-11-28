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

#define SAVE_LEN        500     // 2.5 сек @ 200 Гц (300 окно + 200 дозапись после триггера)
#define WIN_LEN         300     // 1.5 сек (окно инференса)
#define POST_LEN        200     // 1.0 сек дозаписи после команды 'C' от Python
#define STRIDE          50      // 0.25 сек шаг проверки гейта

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
    float amp50;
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

static void send_packet(uint32_t type, const void* payload, uint32_t size) {
    MsgHeader hdr = { PKT_MAGIC, type, size };
    pthread_mutex_lock(&out_mtx);
    fwrite(&hdr, sizeof(hdr), 1, stdout);
    if (size > 0 && payload != NULL) {
        fwrite(payload, 1, size, stdout);
    }
    fflush(stdout);
    pthread_mutex_unlock(&out_mtx);
}

static void ring_push(const Sample* s) {
    ring[ring_head] = *s;
    ring_head = (ring_head + 1) % SAVE_LEN;
    if (ring_count < SAVE_LEN) {
        ring_count++;
    }
}

static int check_gate(float* out_amp50, float* out_gyr_ene) {
    if (ring_count < WIN_LEN) return 0;

    // 1. Размах акселерометра по последним STRIDE (50) точкам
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
    float amp50 = max_a[0] - min_a[0];
    if (max_a[1] - min_a[1] > amp50) amp50 = max_a[1] - min_a[1];
    if (max_a[2] - min_a[2] > amp50) amp50 = max_a[2] - min_a[2];
    *out_amp50 = amp50;
    if (amp50 < AMP_THRESHOLD) return 0;

    // 2. Дисперсия (живость сенсоров) и gyr_energy по последним WIN_LEN (300) точкам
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

static void emit_window(float amp50, float gyr_ene) {
    WindowPayload wp;
    wp.amp50 = amp50;
    wp.gyr_ene = gyr_ene;
    int start = (ring_head - WIN_LEN + SAVE_LEN) % SAVE_LEN;
    for (int i = 0; i < WIN_LEN; i++) {
        wp.samples[i] = ring[(start + i) % SAVE_LEN];
    }
    send_packet(MSG_WINDOW, &wp, (uint32_t)sizeof(wp));
}

static void emit_capture_500(void) {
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
        if (poll(fds, num_fds, -1) > 0) {
            for (int i = 0; i < num_fds; i++) {
                if (fds[i].revents & POLLIN) {
                    while (read(fds[i].fd, &ev, sizeof(ev)) > 0) {
                        if (ev.type == EV_KEY && ev.value == 1) {
                            if (ev.code == KEY_VOLUMEUP) {
                                uint32_t code = 0u; // FALSE POSITIVE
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
    if (!accel || !gyro) return 1;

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
    ASensorEventQueue_setEventRate(queue, accel, 5000); // 200 Гц (5000 мкс)
    ASensorEventQueue_setEventRate(queue, gyro,  5000);

    float last_gx = 0.0f, last_gy = 0.0f, last_gz = 0.0f;
    int capture_countdown = -1;

    while (1) {
        int ident, events;
        void* data;
        while ((ident = ALooper_pollOnce(-1, NULL, &events, &data)) >= 0) {
            if (ident == 1) {
                ASensorEvent event;
                while (ASensorEventQueue_getEvents(queue, &event, 1) > 0) {
                    if (event.type == ASENSOR_TYPE_GYROSCOPE) {
                        last_gx = event.data[0];
                        last_gy = event.data[1];
                        last_gz = event.data[2];
                    } else if (event.type == ASENSOR_TYPE_ACCELEROMETER) {
                        Sample s = {
                            .ts_us = (int64_t)(event.timestamp / 1000LL),
                            .ax = event.data[0],
                            .ay = event.data[1],
                            .az = event.data[2],
                            .gx = last_gx,
                            .gy = last_gy,
                            .gz = last_gz
                        };
                        ring_push(&s);

                        // Проверяем неблокирующую команду 'C' от Python (дозапись +200 точек)
                        if (feedback_enabled) {
                            char cmd;
                            while (read(STDIN_FILENO, &cmd, 1) > 0) {
                                if (cmd == 'C') {
                                    capture_countdown = POST_LEN;
                                }
                            }
                            if (capture_countdown > 0) {
                                capture_countdown--;
                                if (capture_countdown == 0) {
                                    emit_capture_500();
                                    capture_countdown = -1;
                                }
                            }
                        }

                        since_gate++;
                        if (since_gate >= STRIDE) {
                            since_gate = 0;
                            float amp50 = 0.0f, gyr_ene = 0.0f;
                            if (check_gate(&amp50, &gyr_ene)) {
                                emit_window(amp50, gyr_ene);
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}