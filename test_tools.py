
from app.tools import check_conflicts


# تست اول: دو بازه با هم تداخل دارند
result = check_conflicts(
    "2026-12-18T10:00:00",
    "2026-12-18T11:00:00",
    "2026-12-18T10:30:00",
    "2026-12-18T11:30:00"
)

print("Test 1:", result)
assert result["has_conflict"] is True


# تست دوم: دو بازه پشت سر هم هستند
result = check_conflicts(
    "2026-12-18T10:00:00",
    "2026-12-18T11:00:00",
    "2026-12-18T11:00:00",
    "2026-12-18T12:00:00"
)

print("Test 2:", result)
assert result["has_conflict"] is False


# تست سوم: یک بازه داخل بازه دیگر است
result = check_conflicts(
    "2026-12-18T10:00:00",
    "2026-12-18T12:00:00",
    "2026-12-18T10:30:00",
    "2026-12-18T11:00:00"
)

print("Test 3:", result)
assert result["has_conflict"] is True


print("\nAll tests passed!")
