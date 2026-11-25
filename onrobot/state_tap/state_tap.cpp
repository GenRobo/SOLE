// Read-only G1 state tap: rt/lowstate (Unitree DDS) -> the bridge's state packet (onrobot/bridge.py STATE_FMT) over UDP,
// for processes that need the robot's state while Unitree's own controller (or nothing) drives the motors: the perception
// check (onrobot/perception_check.py) runs the encoder on the real sensors with the robot standing in sport mode.
// It never publishes rt/lowcmd and never touches the motion switcher, so it cannot move the robot.
//
// Build on the robot: cmake -S onrobot/state_tap -B onrobot/state_tap/build && cmake --build onrobot/state_tap/build
// Run: onrobot/state_tap/build/state_tap eth0 [-m] [host:port ...]   (default 127.0.0.1:47210 = bridge.STATE_PORT)
// -m: the packet's last byte is lowstate's mode_machine: the bridge's input (bridge.TAP_PORT; run_policy.sh). A Python DDS
// subscriber decoded only ~766 of the 1000 messages/s and lagged the robot by ~110 ms.

#include <arpa/inet.h>
#include <array>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

using namespace unitree::robot;
using unitree_hg::msg::dds_::LowState_;

constexpr int N = 29;
// "<d29f29f29f4f3f3fH4fB": t, q, dq, tau, quat (w x y z), gyro, acc, buttons, lx ly rx ry, mode
constexpr size_t PACKET = 8 + 3 * N * 4 + 4 * 4 + 3 * 4 + 3 * 4 + 2 + 4 * 4 + 1;

static int sock = -1;
static bool send_mode_machine = false;  // -m: the packet's last byte carries mode_machine (the bridge's input), not 0
static std::vector<sockaddr_in> dests;
static std::atomic<long> n_msgs{0}, n_bad_crc{0};
static std::mutex mu;
static LowState_ last;  // for the status line, under mu
static std::atomic<bool> have{false};

static uint32_t crc32_core(const uint32_t *ptr, uint32_t len) {  // Unitree's lowstate CRC (unitree_sdk2 examples)
  uint32_t xbit, data, crc = 0xFFFFFFFF;
  const uint32_t poly = 0x04c11db7;
  for (uint32_t i = 0; i < len; i++) {
    xbit = 1u << 31;
    data = ptr[i];
    for (uint32_t bits = 0; bits < 32; bits++) {
      if (crc & 0x80000000) {
        crc <<= 1;
        crc ^= poly;
      } else {
        crc <<= 1;
      }
      if (data & xbit) crc ^= poly;
      xbit >>= 1;
    }
  }
  return crc;
}

template <typename T>
static void put(uint8_t *&p, T v) {
  std::memcpy(p, &v, sizeof(T));
  p += sizeof(T);
}

static void on_state(const void *message) {
  const LowState_ &s = *static_cast<const LowState_ *>(message);
  if (s.crc() != crc32_core((const uint32_t *)&s, (sizeof(LowState_) >> 2) - 1)) {
    n_bad_crc++;
    return;
  }
  // the bridge's clock: time.monotonic() = CLOCK_MONOTONIC = steady_clock on Linux
  double t = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  uint8_t buf[PACKET];
  uint8_t *p = buf;
  put<double>(p, t);
  for (int i = 0; i < N; i++) put<float>(p, s.motor_state()[i].q());
  for (int i = 0; i < N; i++) put<float>(p, s.motor_state()[i].dq());
  for (int i = 0; i < N; i++) put<float>(p, s.motor_state()[i].tau_est());
  for (int i = 0; i < 4; i++) put<float>(p, s.imu_state().quaternion()[i]);
  for (int i = 0; i < 3; i++) put<float>(p, s.imu_state().gyroscope()[i]);
  for (int i = 0; i < 3; i++) put<float>(p, s.imu_state().accelerometer()[i]);
  const uint8_t *r = s.wireless_remote().data();  // bridge.parse_remote
  uint16_t keys;
  float lx, ly, rx, ry;
  std::memcpy(&keys, r + 2, 2);
  std::memcpy(&lx, r + 4, 4);
  std::memcpy(&rx, r + 8, 4);
  std::memcpy(&ry, r + 12, 4);
  std::memcpy(&ly, r + 20, 4);
  put<uint16_t>(p, keys);
  put<float>(p, lx);
  put<float>(p, ly);
  put<float>(p, rx);
  put<float>(p, ry);
  put<uint8_t>(p, send_mode_machine ? s.mode_machine() : 0);  // else the bridge's mode: DAMP (the tap commands nothing)
  for (const auto &d : dests) sendto(sock, buf, PACKET, 0, (const sockaddr *)&d, sizeof(d));
  {
    std::lock_guard<std::mutex> g(mu);
    last = s;
  }
  have = true;
  n_msgs++;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s IFACE [-m] [host:port ...]\n", argv[0]);
    return 1;
  }
  std::vector<std::string> targets;
  for (int i = 2; i < argc; i++) {
    if (std::string(argv[i]) == "-m") {
      send_mode_machine = true;
    } else {
      targets.push_back(argv[i]);
    }
  }
  if (targets.empty()) targets.push_back("127.0.0.1:47210");
  sock = socket(AF_INET, SOCK_DGRAM, 0);
  for (const auto &hp : targets) {
    auto c = hp.rfind(':');
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(std::stoi(hp.substr(c + 1)));
    if (inet_pton(AF_INET, hp.substr(0, c).c_str(), &a.sin_addr) != 1) {
      std::fprintf(stderr, "bad address %s\n", hp.c_str());
      return 1;
    }
    dests.push_back(a);
  }
  ChannelFactory::Instance()->Init(0, argv[1]);
  ChannelSubscriberPtr<LowState_> sub(new ChannelSubscriber<LowState_>("rt/lowstate"));
  sub->InitChannel(on_state, 1);
  std::printf("state_tap: rt/lowstate on %s -> %zu destination(s), %zu-byte packets (read-only)\n", argv[1], dests.size(), PACKET);
  long prev = 0;
  while (true) {
    std::this_thread::sleep_for(std::chrono::seconds(2));
    long n = n_msgs.load();
    if (have) {
      std::array<float, 3> rpy;
      unsigned mm;
      {
        std::lock_guard<std::mutex> g(mu);
        rpy = last.imu_state().rpy();
        mm = last.mode_machine();
      }
      std::printf("state_tap: %.0f Hz, bad crc %ld, mode_machine %u, imu rpy %+.1f %+.1f %+.1f deg\n", (n - prev) / 2.0,
                  n_bad_crc.load(), mm, rpy[0] * 57.2958, rpy[1] * 57.2958, rpy[2] * 57.2958);
    } else {
      std::printf("state_tap: no rt/lowstate yet (bad crc %ld)\n", n_bad_crc.load());
    }
    std::fflush(stdout);
    prev = n;
  }
}
