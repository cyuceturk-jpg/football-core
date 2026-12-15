"""pitch.py: green pitch mask, near touchline and off-pitch classification (synthetic frame)."""
import numpy as np

from futbol.pitch import classify, field_mask, find_touchline

GRASS = (40, 140, 50)       # RGB grass green
CONCRETE = (110, 110, 115)  # dugout floor


def _scene(w=1280, h=720):
    """Stands (red) at the top, grass in the middle, touchline at y=560 (slightly slanted), a grass strip below it,
    concrete (dugout) from y>=620. A player silhouette (dark) inside the grass."""
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (150, 30, 40)
    img[120:620] = GRASS
    img[620:] = CONCRETE
    for x in range(w):
        y = int(560 + 0.02 * x)
        img[y - 2:y + 2, x] = (235, 235, 235)            # touchline
    img[300:340, 600:615] = (20, 20, 30)                 # player (inner hole)
    return img


def test_field_mask_fills_players_and_excludes_concrete():
    mask, v, k = field_mask(_scene())
    assert k == 2.0
    assert mask[160, 303] == 1                           # the player's spot is filled
    assert mask[340, 320] == 0                           # concrete
    assert mask[30, 320] == 0                            # stands


def test_touchline_found_and_classification():
    img = _scene()
    mask, v, k = field_mask(img)
    line = find_touchline(mask, v)
    assert line is not None
    m, b = line
    assert abs(m - 0.02) < 0.01 and abs(b * k - 560) < 6  # in original pixels y = 560 + 0.02 x

    boxes = np.array([
        [600, 300, 615, 340],     # player: on the pitch
        [900, 520, 920, 590],     # assistant referee: feet ~0.2 heights below the line -> inside
        [300, 540, 320, 612],     # on the grass strip, ~0.8 heights below the line -> "line"
        [500, 600, 520, 680],     # concreteda -> "green"
    ], np.float32)
    on, why = classify(boxes, mask, k, line, line_margin=0.6)
    assert on.tolist() == [True, True, False, False]
    assert why == ["", "", "line", "green"]


def test_no_touchline_on_plain_grass():
    img = np.zeros((720, 1280, 3), np.uint8)
    img[:] = GRASS
    mask, v, _ = field_mask(img)
    assert mask.mean() > 0.99
    assert find_touchline(mask, v) is None
