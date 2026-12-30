"""RetinoLab logo / icon drawn with PIL (no image files needed)."""
from PIL import Image, ImageDraw

MINT = (212, 180, 120)      # champagne gold
INK = (14, 17, 26)


def make_logo(size=256):
    k = 4
    S = size * k
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, S - 1, S - 1), radius=int(S * 0.24), fill=MINT + (255,))
    c = S // 2
    r = int(S * 0.30)
    d.ellipse((c - r, c - r, c + r, c + r), fill=INK + (255,))                 # iris
    r2 = int(S * 0.115)
    d.ellipse((c - r2, c - r2, c + r2, c + r2), fill=MINT + (255,))            # reflex
    w = int(S * 0.055)
    d.line((int(S * 0.20), int(S * 0.80), int(S * 0.80), int(S * 0.20)), fill=(255, 255, 255, 235), width=w)  # streak
    return im.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    import os
    os.makedirs("assets", exist_ok=True)
    make_logo(256).save("assets/app.ico", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    make_logo(256).save("assets/logo.png")
    print("assets written")
