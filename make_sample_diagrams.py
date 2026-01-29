# make_sample_diagrams.py
# Generates example diagrams for testing

import os
from PIL import Image, ImageDraw, ImageFont

os.makedirs("sample_diagrams", exist_ok=True)

def get_font(size=22):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except:
        return ImageFont.load_default()

def draw_sample_simple_loop(path):
    img = Image.new("RGB", (600, 800), "white")
    d = ImageDraw.Draw(img)
    font = get_font(22)

    # Start
    d.ellipse((220, 40, 380, 110), outline="black", width=3)
    d.text((260, 65), "START", font=font, fill="black")

    # x = 1
    d.rectangle((210, 150, 390, 210), outline="black", width=3)
    d.text((245, 170), "x = 1", font=font, fill="black")

    # decision x < 5
    d.polygon([(300,260),(380,330),(300,400),(220,330)], outline="black", width=3)
    d.text((245, 315), "x < 5", font=font, fill="black")

    # x = x + 1
    d.rectangle((210, 440, 390, 500), outline="black", width=3)
    d.text((230, 460), "x = x + 1", font=font, fill="black")

    # END
    d.ellipse((220, 600, 380, 670), outline="black", width=3)
    d.text((270, 625), "END", font=font, fill="black")

    # arrows
    d.line((300,110,300,150), fill="black", width=3)
    d.line((300,210,300,260), fill="black", width=3)
    # true branch → process
    d.line((380,330,460,330,460,470,390,470), fill="black", width=3)
    # process → back to decision
    d.line((300,500,300,560,160,560,160,330,220,330), fill="black", width=3)
    # decision false → END
    d.line((300,400,300,600), fill="black", width=3)

    img.save(path)
    print("Saved", path)

def draw_sample_linear(path):
    img = Image.new("RGB", (600, 600), "white")
    d = ImageDraw.Draw(img)
    font = get_font(22)

    d.ellipse((220,40,380,110), outline="black", width=3)
    d.text((260,65), "START", font=font, fill="black")

    d.rectangle((210,150,390,210), outline="black", width=3)
    d.text((225,170), "a = 5", font=font, fill="black")

    d.rectangle((210,260,390,320), outline="black", width=3)
    d.text((225,280), "b = 10", font=font, fill="black")

    d.rectangle((210,370,390,430), outline="black", width=3)
    d.text((225,390), "c = a + b", font=font, fill="black")

    d.ellipse((220,480,380,550), outline="black", width=3)
    d.text((260,505), "END", font=font, fill="black")

    d.line((300,110,300,150), fill="black", width=3)
    d.line((300,210,300,260), fill="black", width=3)
    d.line((300,320,300,370), fill="black", width=3)
    d.line((300,430,300,480), fill="black", width=3)

    img.save(path)
    print("Saved", path)

def draw_if_else(path):
    """
    Flowchart for:
        a = 10
        if a > 5:
            print("HIGH")
        else:
            print("LOW")
    """
    img = Image.new("RGB", (800, 800), "white")
    d = ImageDraw.Draw(img)
    font = get_font(22)

    # START
    d.ellipse((300, 40, 500, 110), outline="black", width=3)
    d.text((345, 65), "START", font=font, fill="black")

    # a = 10
    d.rectangle((280, 150, 520, 220), outline="black", width=3)
    d.text((340, 175), "a = 10", font=font, fill="black")

    # decision: a > 5 (diamond)
    d.polygon([(400,260),(520,340),(400,420),(280,340)], outline="black", width=3)
    d.text((340, 330), "a > 5", font=font, fill="black")

    # True branch (YES): print HIGH (right)
    d.rectangle((550, 300, 760, 370), outline="black", width=3)
    d.text((565, 320), 'print "HIGH"', font=font, fill="black")

    # False branch (NO): print LOW (left)
    d.rectangle((40, 300, 250, 370), outline="black", width=3)
    d.text((60, 320), 'print "LOW"', font=font, fill="black")

    # END
    d.ellipse((300, 500, 500, 570), outline="black", width=3)
    d.text((355, 525), "END", font=font, fill="black")

    # arrows
    # START -> a=10
    d.line((400,110,400,150), fill="black", width=3)
    # a=10 -> decision
    d.line((400,220,400,260), fill="black", width=3)

    # decision YES to HIGH (right)
    d.line((520,340,550,340), fill="black", width=3)
    d.line((655,370,655,500), fill="black", width=3)
    d.line((655,500,500,500), fill="black", width=3)

    # decision NO to LOW (left)
    d.line((280,340,250,340), fill="black", width=3)
    d.line((145,370,145,500), fill="black", width=3)
    d.line((145,500,300,500), fill="black", width=3)

    img.save(path)
    print("Saved", path)

if __name__ == "__main__":
    draw_sample_simple_loop("sample_diagrams/simple_loop.png")
    draw_sample_linear("sample_diagrams/linear_sequence.png")
    draw_if_else("sample_diagrams/if_else.png")
