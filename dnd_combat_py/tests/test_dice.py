import random

from grid_env.dice import average_damage, roll_d20, roll_damage


def test_d20_in_range():
    rng = random.Random(0)
    for _ in range(200):
        assert 1 <= roll_d20(rng) <= 20


def test_advantage_beats_disadvantage_on_average():
    rng = random.Random(1)
    n = 4000
    adv = sum(roll_d20(rng, advantage=True) for _ in range(n)) / n
    dis = sum(roll_d20(rng, disadvantage=True) for _ in range(n)) / n
    assert adv > 13 > dis


def test_advantage_and_disadvantage_cancel():
    # both flags -> flat distribution, mean ~10.5
    rng = random.Random(2)
    n = 4000
    mean = sum(roll_d20(rng, advantage=True, disadvantage=True) for _ in range(n)) / n
    assert 10.0 < mean < 11.0


def test_roll_damage_deterministic_with_seed():
    a = roll_damage(random.Random(5), "2d6 + 3")
    b = roll_damage(random.Random(5), "2d6 + 3")
    assert a == b
    assert 5 <= a <= 15


def test_roll_damage_crit_doubles_dice_not_modifier():
    # 2d6+3: normal in [5,15]; crit doubles dice -> 4d6+3 in [7,27]
    crits = [roll_damage(random.Random(i), "2d6 + 3", critical=True) for i in range(50)]
    assert max(crits) > 15


def test_average_damage():
    assert average_damage("2d6 + 3") == 10.0
    assert average_damage("1d8") == 4.5
    assert average_damage(None) == 0.0
    assert average_damage("0") == 0.0
