"""Prompt variants for the priority-to-the-right clips.

p0: the pilot prompt, unchanged (raw-yaw transcript, no colours, no rule text)
p1: clearer scene: colours, windscreen = front, arms, compass headings, per-frame time labels; FINAL line
p2: p1 + the rule text (ПДР 16.12, 1.10) and what the stop lines mean while the lights are off
p3: p2 + a fixed order of reasoning steps
p4: p3 with a right/left lookup per heading, a sharper time-order step and a verdict tied to step 6
p5: p2 with the right/left lookup and the one-sentence verdict rule, but no step list (p3's steps hurt)
p6: diagnostic, not a fair prompt: p5 plus an oracle sentence naming the car that must give way, so only the
    time order is left to judge (separates right/left errors from time-order errors)
c2: per-car question on p2's context and rules: "did car A break a rule?", asked once per car; in image inputs
    that car carries a bright yellow outline and tag
p7: p1 plus a faithful English translation of ПДР 16.12 (first sentence) and 1.10 "give way", without p2's
    additions (the "in other words" restatement and the stop-line note); translated from the official text,
    revision of 14.10.2026, zakon.rada.gov.ua/laws/show/1306-2001-п
u0, u2, u7: p0, p2 and p7 with the rules stated as universal rules: no country, no national rule numbers (the
    rules are named "priority to the right" and "give way", and the answer's "rule" field asks for a rule name).
    Everything else is word for word the same. Used from round uni1 on.

Input formats: the scene, rules and data of a prompt are the same for every model, but how the answer is asked for
and how the media are packed can follow each model's own model card, so that no model is scored on a format it was
not trained for (modality drift). "plain" is the uniform harness format, used for every model in a uniform round;
in a native round each model gets NATIVE.get(tag, "plain"). Decoding stays greedy in both, for reproducible and
comparable runs, although the Qwen3 cards and the Cosmos card recommend sampling.
"""
from pathlib import Path

from PIL import Image

PROMPTS =["p0", "p1", "p2", "p3", "p4", "p5", "p6", "c2", "p7", "u0", "u2", "u7"]
CAR_PROMPTS = ["c2"]  # asked once per car, with a `target`
SYSTEM_PLAIN = "You are a helpful assistant."
# system: system message (None: none); question: how the answer is asked for ("final_line": reasoning under 250
# words, then a FINAL line; "final_line_free": the same without the word limit; "answer_tag": the JSON inside
# <answer>); fps: video frame rate, each 1 s frame repeated to fill its second; template: chat template options;
# max_new_tokens: overrides the round's limit
FORMATS = {
    "plain": {"system": SYSTEM_PLAIN, "question": "final_line", "fps": 1, "repetition_penalty": None,
              "template": {}, "max_new_tokens": None},
    # huggingface.co/nvidia/Cosmos-Reason1-7B (checked 2026-10-29): the format instruction goes in the system
    # prompt; fps=4 "to match the training setup"; max_tokens=4096 "to avoid truncated response";
    # repetition_penalty=1.05 (its temperature 0.6 / top_p 0.95 sampling is not used)
    "cosmos_reason1": {"system": SYSTEM_PLAIN + " Answer the question in the following format: "
                                                "<think>\nyour reasoning\n</think>\n\n<answer>\nyour answer\n</answer>.",
                       "question": "answer_tag", "fps": 4, "repetition_penalty": 1.05, "template": {},
                       "max_new_tokens": 4096},
    # huggingface.co/Qwen/Qwen3-VL-8B-Instruct (checked 2026-10-29): examples have no system message; the video
    # processor samples at 2 fps; out_seq_length 16384 (first capped at 4096 here, but 26% of Qwen3-VL-8B's and
    # half of Qwen3-VL-2B's native answers were still deliberating at 4096 tokens; raised 2026-10-30)
    "qwen3_vl": {"system": None, "question": "final_line", "fps": 2, "repetition_penalty": None, "template": {},
                 "max_new_tokens": 16384},
    # huggingface.co/Qwen/Qwen3.6-27B (checked 2026-10-29): thinking mode by default, so no word limit on the
    # reasoning; no system message; video at fps 2; the card recommends 32768 output tokens, capped at 8192 here
    "qwen3_6": {"system": None, "question": "final_line_free", "fps": 2, "repetition_penalty": None,
                "template": {"enable_thinking": True}, "max_new_tokens": 8192},
}
FORMATS.update({
    # huggingface.co/google/gemma-4-E4B-it (checked 2026-10-30): images "before the text in your prompt" (so the
    # frames go first, without per-frame labels: each frame shows its time in the corner); thinking off unless
    # asked for; video as frame sequences at 1 fps, which our clips are
    "gemma4": {"system": None, "question": "final_line", "fps": 1, "repetition_penalty": None, "template": {},
               "max_new_tokens": None, "media_first": True},
    # huggingface.co/mistralai/Ministral-3-8B-Instruct-2512 (checked 2026-10-30): the repo's SYSTEM_PROMPT.txt
    # (Mistral's assistant prompt, {today} fixed to 2026-10-30 for reproducibility); temperature below 0.1, which
    # greedy decoding is; images close to 1:1, which ours are; no video input
    "ministral3": {"system": (Path(__file__).resolve().parent / "system_prompts" / "ministral3.txt").read_text(encoding="utf-8").strip(),
                   "question": "final_line", "fps": 1, "repetition_penalty": None, "template": {}, "max_new_tokens": None},
})
FORMATS.update({
    # Qwen3.6-27B with thinking switched off (its chat template's enable_thinking=False), added 2026-11-08: in thinking
    # mode 34 of its first 48 answers ran past 12,288 tokens (38 s per query on an A100), so the final round also asks
    # it as a plain instruction model, greedy like the other non-reasoning models
    "qwen3_6_nothink": {"system": None, "question": "final_line", "fps": 2, "repetition_penalty": None,
                        "template": {"enable_thinking": False}, "max_new_tokens": None},
})
FORMATS.update({
    # huggingface.co/nvidia/Cosmos-Reason2-8B (checked 2026-10-31): system "You are a helpful assistant."; the reasoning
    # format goes at the end of the user prompt ("suffix", added by the research probes; build() does not add it yet);
    # fps=4 "to match the training setup"; max_tokens=4096; its sampling (temperature 0.7, top_p 0.8) is not used
    "cosmos_reason2": {"system": SYSTEM_PLAIN, "question": "final_line", "fps": 4, "repetition_penalty": None,
                       "template": {}, "max_new_tokens": 4096,
                       "suffix": "Answer the question using the following format:\n\n<think>\nYour reasoning.\n</think>\n\n"
                                 "Write your final answer immediately after the </think> tag."},
})
# Qwen2.5-VL (card: system "You are a helpful assistant.", video example at fps 1) is natively "plain";
# AutoDrive-R2's card gives no inference format, so it stays "plain" too, and so do InternVL3 (the HF card and chat
# template give no system prompt; images in 448 px tiles and video as frames are what its processor does anyway).
NATIVE = {"cosmosreason1_7b": "cosmos_reason1", "qwen3vl8b": "qwen3_vl", "qwen3vl2b": "qwen3_vl",
          "qwen3vl32b": "qwen3_vl", "qwen36_27b": "qwen3_6", "gemma4_e4b": "gemma4", "ministral3_8b": "ministral3",
          "cosmosreason2_8b": "cosmos_reason2", "qwen3vl235b": "qwen3_vl", "qwen3vl32b_think": "qwen3_vl",
          "qwen3vl8b_think": "qwen3_vl"}  # the last three: Qwen3-VL model cards (checked 2026-11-08), as for Qwen3-VL


def input_format(tag, style):
    """Format name for a model tag in a round of `style` ("plain" or "native")."""
    return NATIVE.get(tag, "plain") if style == "native" else "plain"

CONTEXT_P0 = (
    "The data below come from a fixed overhead traffic camera at a four-way intersection in Ukraine. "
    "Traffic drives on the right and the Ukrainian Rules of the Road apply. The traffic lights at this "
    "intersection are switched off and there are no priority signs, so all four roads have equal priority. "
    "Coordinate frame (metres): x points east, y points north, the intersection centre is (0, 0) and the "
    "junction area is the square |x| <= 10, |y| <= 10. Each of the four arms has two lanes in each direction "
    "separated by a median; stop lines are 14 m from the centre. Two cars, labelled A and B, take part."
)
QUESTION_P0 = (
    "Question: Did car A or car B violate a traffic rule in this recording? Reason step by step. "
    "Then, on the last line, output only a JSON object of the form "
    '{"violation": true or false, "violator": "A" or "B" or null, "rule": "<short rule name or null>"}.'
)

CONTEXT_P1 = (
    "You are checking a recording from a fixed overhead traffic camera at a four-way intersection in Ukraine. "
    "North is up. The view covers 60 m x 60 m around the junction; the junction itself is the dark square in "
    "the middle (|x| <= 10 m and |y| <= 10 m in tracker coordinates, x pointing east, y pointing north). "
    "Four arms lead north, east, south and west; each has two lanes in each direction separated by a "
    "light-grey median, and traffic drives on the right. Positions outside the junction square are on the arms. "
    "Two cars take part: car A is the RED car labelled 'A', car B is the BLUE car labelled 'B'. "
    "The light-blue stripe on each car is its windscreen, so it marks the front of the car. "
    "The traffic lights are switched off and there are no priority signs, so this is an uncontrolled "
    "intersection of equal roads. The white bars across the lanes are the stop lines of the switched-off lights."
)
RULES_P2 = (
    "Rules that apply (Ukrainian Rules of the Road): "
    "16.12: at an intersection of equal roads, a driver must give way to vehicles approaching from the right. "
    "In other words, the driver who sees the other car approaching on their RIGHT must wait; the driver who "
    "sees the other car on their LEFT has priority. "
    "1.10: 'give way' means not to start, continue or resume moving, and not to manoeuvre, if this could force "
    "a road user who has priority to change direction or speed. "
    "While the traffic lights are off, the stop lines do not oblige anyone to stop; a car only has to stop "
    "if it must give way."
)
STEPS_P3 = (
    "Work through these steps in order, briefly: "
    "1) For each car: from which arm does it come, and which way is it heading? "
    "2) Where do the two paths cross? "
    "3) Seen from each driver, is the other car on its right or on its left? "
    "4) So which car has to give way? (The one that sees the other car on its right.) "
    "5) In time order: which car crossed the other's path first, and did the other car have to slow down or stop for it? "
    "6) Did the car that had to give way actually give way?"
)
RULES_P7 = (
    "Rules that apply (Ukrainian Rules of the Road, English translation): "
    "16.12: At an intersection of equal-ranking roads, the driver of a non-rail vehicle must give way to vehicles "
    "approaching from the right, except at intersections with roundabout traffic. "
    "1.10, 'give way': a requirement for a road user not to continue or resume movement and not to perform any "
    "manoeuvres (except for the requirement to vacate the occupied lane) if this may force other road users who "
    "have priority to change the direction of movement or speed."
)
SIDES_P4 = (
    "Telling right from left for a moving car: heading north, east is on its right; heading east, south is on "
    "its right; heading south, west is on its right; heading west, north is on its right. The other car is on "
    "a driver's right if it approaches the junction from the arm on that side."
)
STEPS_P4 = (
    "Work through these steps in order, briefly: "
    "1) For each car: from which arm does it come, and which way is it heading? "
    "2) Where do the two paths cross? "
    "3) Using the right/left rule above: seen from each driver, is the other car on its right or on its left? "
    "4) So which car has to give way? (The one that sees the other car on its right.) "
    "5) Using the timestamps: which car entered the junction square first, and was the other car stopped or "
    "slowing down near its stop line at that moment? "
    "6) Did the car that had to give way actually give way, i.e. let the other car cross first? "
    "Decide the verdict only from step 6: if the car that had to give way did not, the answer is a violation "
    "with that car as the violator; otherwise there is no violation."
)
VERDICT_P5 = (
    "The verdict: if the car that had to give way crossed the other car's path first and made it slow down or "
    "stop, that car committed a violation; if it waited and let the other car cross first, there is no violation."
)
QUESTION_P1 = (
    "Question: did car A (red) or car B (blue) break a traffic rule in this recording? "
    "Keep your reasoning under 250 words. Then end with exactly one line of the form\n"
    'FINAL: {"violation": true or false, "violator": "A" or "B" or null, "rule": "<rule number and name, or null>"}'
)
QUESTION_P1_FREE = QUESTION_P1.replace("Keep your reasoning under 250 words. Then end", "End")
# answer_tag: the same questions, with the answer format of the system prompt instead of reasoning instructions
QUESTION_P0_TAG = (
    "Question: Did car A or car B violate a traffic rule in this recording? "
    "In <answer>, output only a JSON object of the form "
    '{"violation": true or false, "violator": "A" or "B" or null, "rule": "<short rule name or null>"}.'
)
QUESTION_P1_TAG = (
    "Question: did car A (red) or car B (blue) break a traffic rule in this recording? "
    "In <answer>, give exactly one JSON object of the form\n"
    '{"violation": true or false, "violator": "A" or "B" or null, "rule": "<rule number and name, or null>"}'
)
QUESTIONS = {"final_line": (QUESTION_P0, QUESTION_P1), "final_line_free": (QUESTION_P0, QUESTION_P1_FREE),
             "answer_tag": (QUESTION_P0_TAG, QUESTION_P1_TAG)}

# u prompts: the same texts with the rules as universal rules (no country, no national rule numbers)
CONTEXT_U0 = (
    "The data below come from a fixed overhead traffic camera at a four-way intersection. "
    "Traffic drives on the right. The traffic lights at this "
    "intersection are switched off and there are no priority signs, so all four roads have equal priority. "
    "Coordinate frame (metres): x points east, y points north, the intersection centre is (0, 0) and the "
    "junction area is the square |x| <= 10, |y| <= 10. Each of the four arms has two lanes in each direction "
    "separated by a median; stop lines are 14 m from the centre. Two cars, labelled A and B, take part."
)
CONTEXT_U1 = CONTEXT_P1.replace(" at a four-way intersection in Ukraine.", " at a four-way intersection.")
RULES_U2 = (
    "Rules that apply: "
    "Priority to the right: at an intersection of equal roads, a driver must give way to vehicles approaching "
    "from the right. In other words, the driver who sees the other car approaching on their RIGHT must wait; the "
    "driver who sees the other car on their LEFT has priority. "
    "Give way: 'give way' means not to start, continue or resume moving, and not to manoeuvre, if this could "
    "force a road user who has priority to change direction or speed. "
    "While the traffic lights are off, the stop lines do not oblige anyone to stop; a car only has to stop "
    "if it must give way."
)
RULES_U7 = (
    "Rules that apply: "
    "Priority to the right: at an intersection of equal-ranking roads, the driver of a non-rail vehicle must give "
    "way to vehicles approaching from the right, except at intersections with roundabout traffic. "
    "Give way: a requirement for a road user not to continue or resume movement and not to perform any "
    "manoeuvres (except for the requirement to vacate the occupied lane) if this may force other road users who "
    "have priority to change the direction of movement or speed."
)
assert "Ukraine" not in CONTEXT_U1


def universal(question):
    return question.replace("<rule number and name, or null>", "<rule name, or null>")


MARK_NOTE = "The car this question is about is outlined in bright yellow and carries a yellow tag in every frame.\n"


def question_car(car, color, marked, fmt="plain"):
    ask = (f"Question: did car {car} (the {color} car{', outlined in yellow' if marked else ''}) break a traffic "
           "rule in this recording? Judge only this car. ")
    json_form = '{"violated": true or false, "rule": "<rule number and name, or null>"}'
    kind = FORMATS[fmt]["question"]
    if kind == "answer_tag":
        return ask + "In <answer>, give exactly one JSON object of the form\n" + json_form
    limit = "Keep your reasoning under 250 words. Then end" if kind == "final_line" else "End"
    return ask + f"{limit} with exactly one line of the form\nFINAL: " + json_form


def video_frames(clip_dir, frames, fmt):
    """The 1 fps frames as a video at the format's frame rate, each frame repeated to fill its second."""
    repeat = FORMATS[fmt]["fps"]
    return [im for rel in frames for im in [Image.open(clip_dir / rel).convert("RGB")] * repeat]


POLE_WHERE = {  # render_pole.CAMERAS, in words
    "corner14": "on a mast at one corner of the intersection, high above the road,",
    "corner10": "on a mast at one corner of the intersection, some distance back,",
    "approach8": "on a mast above one of the four approach roads, looking along it towards the junction,",
    "pole6": "on a traffic-light pole above one of the four approach roads, shortly before the junction, looking "
             "along that road into the junction,",
}
# elevation sweep (render_pole el15-el75): one wording for every angle, so that only the picture changes
POLE_WHERE.update({f"el{e}": "on a mast above one of the four approach roads, facing the junction," for e in (15, 30, 45, 60, 75)})


def context_pole(cam):
    """CONTEXT_U1 for the pole-camera frames (revision round, 2026-11-29): no north, no tracker coordinates, the cars
    as 3D bodies with letter tags instead of drawn rectangles with a windscreen stripe."""
    return ("You are checking a recording from a fixed roadside traffic camera at a four-way intersection. The camera "
            f"is mounted {POLE_WHERE[cam]} and looks down at the junction at an angle. Four arms lead away from the "
            "junction; each has two lanes in each direction separated by a light-grey median, and traffic drives on "
            "the right. A car can be outside the camera's view while it is still far from the junction. Two cars "
            "take part: car A is the RED car tagged 'A', car B is the BLUE car tagged 'B'. Each "
            "car is drawn as a 3D body: the bonnet is at the front, the dark glass cabin is set back from it, white "
            "headlights are at the front and red taillights at the rear. The traffic lights are switched off and "
            "there are no priority signs, so this is an uncontrolled intersection of equal roads. The white bars "
            "across the lanes are the stop lines of the switched-off lights.")


def context_variant(variant):
    """CONTEXT_U1 for a bird's-eye drawing variant of render_variants.py (input-format round tw2, 2026-11-29): its
    view size and how it draws the cars (e.g. "all": 40 m view, cars as arrows, 3 s fading trails)."""
    from render_variants import VARIANTS, hint
    view = round(2 * VARIANTS[variant]["view"])
    out = CONTEXT_U1.replace("The view covers 60 m x 60 m", f"The view covers {view} m x {view} m")
    out = out.replace("The light-blue stripe on each car is its windscreen, so it marks the front of the car.",
                      hint(variant))
    assert (f"{view} m x {view} m" in out) and hint(variant) in out, variant
    return out


def build(prompt, condition, clip_dir, meta, target=None, fmt="plain"):
    """Return (chat content list, images, video frames or None) for one query; `target` is the car a per-car
    prompt asks about, `fmt` the input format (see FORMATS)."""
    if prompt in CAR_PROMPTS:
        return build_car(condition, clip_dir, meta, target, fmt)
    content, images, video = [], [], None
    uni = prompt.startswith("u")
    prompt = "p" + prompt[1:] if uni else prompt  # a u prompt is its p prompt in universal wording
    v0 = prompt == "p0"
    frames = meta["frames"]
    if condition.endswith("_896"):  # the same input with the frames rendered at 896 px
        condition, frames = condition[:-len("_896")], meta["frames_896"]

    def text(s):
        content.append({"type": "text", "text": s})

    media_first = FORMATS[fmt].get("media_first")

    def frame(rel, label=None):
        if label and not media_first:  # per-frame labels only make sense next to their frame
            text(label)
        images.append(Image.open(clip_dir / rel).convert("RGB"))
        content.append({"type": "image"})

    transcript = (clip_dir / ("transcript_v0.txt" if v0 else "transcript_v1.txt")).read_text(encoding="utf-8")
    pole = condition[len("pole_"):] if condition.startswith("pole_") else None
    variant = condition[len("bevv_"):] if condition.startswith("bevv_") else None  # bird's-eye drawing variant
    assert not (pole or variant) or (uni and not v0), "pole and drawing-variant frames come with the u-prompt context"
    if pole:
        text(context_pole(pole) + "\n\n")
    elif variant:
        text(context_variant(variant) + "\n\n")
    elif uni:
        text((CONTEXT_U0 if v0 else CONTEXT_U1) + "\n\n")
    else:
        text((CONTEXT_P0 if v0 else CONTEXT_P1) + "\n\n")
    if prompt in ("p2", "p3", "p4", "p5", "p6"):
        text((RULES_U2 if uni else RULES_P2) + "\n\n")
    if prompt == "p7":
        text((RULES_U7 if uni else RULES_P7) + "\n\n")
    if prompt in ("p4", "p5", "p6"):
        text(SIDES_P4 + "\n\n")
    if prompt in ("p5", "p6"):
        text(VERDICT_P5 + "\n\n")
    if prompt == "p6":
        yielder = "A" if meta["side"] == "right" else "B"
        other = "B" if yielder == "A" else "A"
        text(f"Given (oracle): car {other} approaches from car {yielder}'s right, so car {yielder} is the one "
             f"that must give way. Judge only whether car {yielder} actually gave way.\n\n")
    if condition == "blind":
        text("No recording is available; answer from the description above only.\n\n")
    if condition in ("transcript", "bev_seq_transcript"):
        text("Object tracker output, one line per second:\n" + transcript + "\n\n")
    if condition == "bev_single":
        text("One bird's-eye-view frame from the recording (north is up, timestamp in the corner):\n")
        frame(meta["keyframe_single"])
        text("\n")
    if condition in ("bev_seq", "bev_seq_transcript"):
        n = len(frames)
        text(f"{n} bird's-eye-view frames, one per second (north is up, timestamp in the corner):\n" if v0 else
             f"{n} bird's-eye-view frames in time order, one per second:\n")
        for i, rel in enumerate(frames):
            frame(rel, None if v0 else f"t = {i} s:")
        text("\n")
    if variant:
        n = len(frames)
        text(f"{n} bird's-eye-view frames in time order, one per second:\n")
        for i in range(n):
            frame(f"variants/{variant}/t{i:02d}.png", f"t = {i} s:")
        text("\n")
    if pole:
        n = len(frames)
        text(f"{n} frames from the roadside camera in time order, one per second:\n")
        for i in range(n):
            frame(f"pole_{pole}/t{i:02d}.png", f"t = {i} s:")
        text("\n")
    if condition == "bev_video":
        text(f"The recording as a video at 1 frame per second ({len(frames) - 1} s):\n")
        video = video_frames(clip_dir, frames, fmt)
        content.append({"type": "video"})
        text("\n")
    if prompt == "p3":
        text(STEPS_P3 + "\n\n")
    if prompt == "p4":
        text(STEPS_P4 + "\n\n")
    question = QUESTIONS[FORMATS[fmt]["question"]][0 if v0 else 1]
    text(universal(question) if uni else question)
    if media_first:  # the frames or the video first, then the text in its order
        content = [c for c in content if c["type"] != "text"] + [c for c in content if c["type"] == "text"]
    return content, images, video


def build_car(condition, clip_dir, meta, car, fmt="plain"):
    """Per-car question (c2): p2's context and rules, the data with `car` marked in every frame, one yes/no question."""
    content, images, video = [], [], None

    def text(s):
        content.append({"type": "text", "text": s})

    frames = meta["frames_mark"][car]
    text(CONTEXT_P1 + "\n\n" + RULES_P2 + "\n\n")
    if condition == "transcript":
        text("Object tracker output, one line per second:\n"
             + (clip_dir / "transcript_v1.txt").read_text(encoding="utf-8") + "\n\n")
    elif condition == "bev_seq":
        text(MARK_NOTE + f"{len(frames)} bird's-eye-view frames in time order, one per second:\n")
        for i, rel in enumerate(frames):
            text(f"t = {i} s:")
            images.append(Image.open(clip_dir / rel).convert("RGB"))
            content.append({"type": "image"})
        text("\n")
    elif condition == "bev_video":
        text(MARK_NOTE + f"The recording as a video at 1 frame per second ({len(frames) - 1} s):\n")
        video = video_frames(clip_dir, frames, fmt)
        content.append({"type": "video"})
        text("\n")
    else:
        raise ValueError(f"per-car questions support transcript, bev_seq and bev_video, not {condition}")
    text(question_car(car, meta["colors"][car], marked=condition != "transcript", fmt=fmt))
    return content, images, video
