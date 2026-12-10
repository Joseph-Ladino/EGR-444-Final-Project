import atexit
import statistics
import time
import RPi.GPIO as GPIO

TRIG_PIN = 24
ECHO_PIN = 23

_initialized = False


def _init_gpio():
    global _initialized
    if not _initialized:
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(TRIG_PIN, GPIO.OUT, initial=GPIO.LOW)
        GPIO.setup(ECHO_PIN, GPIO.IN)
        atexit.register(GPIO.cleanup)
        time.sleep(0.05)  # let trigger line settle
        _initialized = True


def _single_reading(timeout_s=0.03):
    """Returns a single distance reading in mm, or None on timeout."""
    GPIO.output(TRIG_PIN, GPIO.HIGH)
    time.sleep(0.00001)  # 10us pulse
    GPIO.output(TRIG_PIN, GPIO.LOW)

    deadline = time.perf_counter() + timeout_s
    while GPIO.input(ECHO_PIN) == 0:
        if time.perf_counter() > deadline:
            return None
    pulse_start = time.perf_counter()

    deadline = pulse_start + timeout_s
    while GPIO.input(ECHO_PIN) == 1:
        if time.perf_counter() > deadline:
            return None
    pulse_end = time.perf_counter()

    # 343,000 mm/s round-trip -> distance in mm
    return (pulse_end - pulse_start) * 343000.0 / 2.0


def get_distance(samples=5, timeout_s=0.03):
    """Returns median distance in mm across multiple pings, or None if all fail."""
    _init_gpio()
    readings = []

    for _ in range(samples):
        d = _single_reading(timeout_s=timeout_s)
        if d is not None:
            readings.append(d)
        time.sleep(0.06)  # 60ms cooldown so old echoes die out

    if not readings:
        return None
    return statistics.median(readings)


if __name__ == "__main__":
    try:
        while True:
            dist = get_distance()
            print(f"Distance: {dist:.2f} mm" if dist is not None else "Timeout")
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
