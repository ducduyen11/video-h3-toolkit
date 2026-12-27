r"""How long a take has to be for its line: python tools\do-dai.py "LINE" [--after SECONDS]

    PY tools\do-dai.py "Hôm nay trời đẹp quá!" --after 0.5

H3 speaks 0.32 s a syllable (16 Vietnamese lines as they were filmed: 0.28 to 0.41) and needs about 0.6 s around the line. What is left over it fills with
pauses and with words nobody wrote (0 of 4 takes at 2.3 s, 2 of 4 at 6.6 s for the same line, voice lab of github.com/matlowai/h3-audio-explorations). --after: what the face
does once the line is said. The answer is on H3's grid of 17k+5 pictures (24 a second), and the next length up, for a line that is said slowly.
"""
import argparse
import re

SYLLABLE, AROUND, SLACK, FPS = 0.32, 0.6, 0.1, 24


def syllables(line):
    """Vietnamese writes one word for one syllable; figures and abbreviations are read out longer than they look."""
    if re.search(r"\d|[A-ZĐ]{2,}", line):
        raise ValueError("write figures and abbreviations the way they are spoken: " + line)
    return len(re.findall(r"\w+", line))


def frames(line, after=0.0):
    need = (AROUND + SYLLABLE * syllables(line) + after - SLACK) * FPS
    n = 22
    while n < need:
        n += 17
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("line")
    p.add_argument("--after", type=float, default=0.0)
    a = p.parse_args()
    n = frames(a.line, a.after)
    print(f"{syllables(a.line)} syllables: --frames {n} ({n / FPS:.2f} s); slowly said: {n + 17} ({(n + 17) / FPS:.2f} s)")
