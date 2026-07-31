# =============================================================================
# 
#
# Copyright (c) 2026 Futurewei Technologies, Inc.
#
# All rights reserved.
# Licensed under the MIT License (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#      https://opensource.org/licenses/MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A 
# PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT 
# HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION 
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE 
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# =============================================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .gz_morphology_tree import GalaxyZooMorphologyTree


@dataclass(frozen=True)
class OptionCard:
    pheno: str
    phys: str | None = None


SURVEY_CONTEXTS: dict[str, str] = {
    "euclid": (
        "IMAGE CONTEXT: Euclid space telescope cutout. The image is very sharp. "
        "Use visible structure only. Possible artifacts include diffraction spikes, "
        "saturated bright stars, satellite trails, and ring or doughnut shaped "
        "dichroic ghost reflections."
    ),
    "cosmic_dawn": (
        "IMAGE CONTEXT: Ground-based Hyper Suprime-Cam color cutout. The data are "
        "deep but seeing-limited, so fine structure is blurred relative to space "
        "imaging. Many galaxies are small, faint, irregular, or clumpy. If visible "
        "structure cannot be resolved, answer as if the galaxy is smooth or "
        "featureless."
    ),
}


OPTION_CARDS: dict[str, dict[str, OptionCard]] = {
    "smooth-or-featured": {
        "smooth": OptionCard(
            "Brightness rises gradually to one peak and fades smoothly outward; no arms, "
            "bar, dust lane, clumps, sharp disk edge, or other internal structure.",
            "Relaxed spheroids and some face-on lenticulars can appear as featureless light profiles.",
        ),
        "featured-or-disk": OptionCard(
            "Any visible internal structure counts: spiral arms, bar, dust lane, bright "
            "clumps, ring, or a clearly disk-like shape such as a thin strip or sharp-edged oval.",
            "Rotating stellar disks can sustain thin organized structures that spheroids cannot.",
        ),
        "problem": OptionCard(
            "The central subject is a star, image artifact, or bad cutout rather than a clean galaxy.",
            "Non-galaxy subjects should leave the normal morphology tree.",
        ),
    },
    "how-rounded": {
        "round": OptionCard(
            "The smooth outline is approximately circular, with axis ratio near one.",
            "A spheroid can look round when intrinsically round or viewed near face-on.",
        ),
        "in-between": OptionCard(
            "The smooth outline is clearly elliptical but not extremely elongated.",
            "Flattened or inclined spheroids often appear moderately elliptical.",
        ),
        "cigar-shaped": OptionCard(
            "The smooth outline is strongly elongated, roughly three-to-one or more, with fuzzy rounded ends.",
            "Highly flattened or prolate spheroids can appear cigar-like.",
        ),
    },
    "disk-edge-on": {
        "yes": OptionCard(
            "A thin, strongly elongated streak with sharp falloff across the short axis; may show a central bulge bump or dust lane.",
            "A geometrically thin disk appears line-like when viewed nearly side-on.",
        ),
        "no": OptionCard(
            "The galaxy is face-on or moderately inclined, with two-dimensional structure visible across its face.",
            "At lower inclination the disk plane is open to view.",
        ),
    },
    "edge-on-bulge": {
        "rounded": OptionCard(
            "A smooth round or elliptical swelling protrudes above and below the disk midplane at the center.",
            "A classical bulge is a central spheroid embedded in the disk.",
        ),
        "boxy": OptionCard(
            "The central swelling has a flattened, rectangular, X-shaped, or peanut-shaped outline.",
            "A buckled bar viewed side-on can make boxy or peanut-shaped isophotes.",
        ),
        "none": OptionCard(
            "The edge-on strip has roughly uniform thickness through the center, with no central swelling.",
            "A pure disk can lack a prominent central bulge.",
        ),
    },
    "clumps": {
        "yes": OptionCard(
            "One or more compact bright knots are embedded in the galaxy away from the central nucleus, giving a patchy look.",
            "Bright clumps often trace concentrated star-forming regions in gas-rich disks.",
        ),
        "no": OptionCard(
            "The light is smooth or organized into continuous arms, bars, or disk structure without discrete bright knots.",
            "A more stable disk or lower gas fraction can lack giant clumps.",
        ),
    },
    "has-spiral-arms": {
        "yes": OptionCard(
            "At least one curved arc or whorl winds around the center, even if faint, patchy, or fragmentary.",
            "Disk shear and density waves can organize stars and gas into trailing arms.",
        ),
        "no": OptionCard(
            "The galaxy may be featured for another reason, but there are no curved arm-like arcs around the center.",
            "Featured structure is not the same as a spiral arm pattern.",
        ),
    },
    "spiral-winding": {
        "tight": OptionCard(
            "Arms are nearly circular, wrap closely around the center, and have narrow gaps between wraps.",
            "Tighter arms are often associated with earlier, more bulge-dominated spirals.",
        ),
        "medium": OptionCard(
            "Arms clearly wind around the center with an intermediate opening angle and visible gaps.",
            "Intermediate pitch angles lie between tightly wrapped and open late-type arms.",
        ),
        "loose": OptionCard(
            "Arms are wide open, sweep outward quickly, or look like broad comma-shaped segments.",
            "Loose arms are often associated with later, more disk-dominated spirals.",
        ),
    },
    "spiral-arm-count": {
        "1": OptionCard(
            "One distinct arm emerges near the center or bar and forms a lopsided one-armed spiral.",
            "Asymmetric modes or interactions can produce one dominant arm.",
        ),
        "2": OptionCard(
            "Two distinct arms emerge near the center or bar ends and can be followed as separate arcs.",
            "Two-armed modes are dynamically common in disk galaxies.",
        ),
        "3": OptionCard(
            "Three distinct arms can be traced from the inner galaxy.",
            "Multiple spiral modes can coexist in the disk.",
        ),
        "4": OptionCard(
            "Four distinct arms can be traced from the inner galaxy.",
            "Multi-arm spiral structure can arise from disk instabilities or perturbations.",
        ),
        "more-than-4": OptionCard(
            "More than four arms are individually traceable as separate coherent arcs.",
            "Many-arm patterns can appear in flocculent or perturbed disks.",
        ),
        "cant-tell": OptionCard(
            "The spiral texture is too fragmented, feathery, faint, or overlapping to count distinct global arms.",
            "Volunteer labels often overlap here with many-arm cases because the count is intrinsically ambiguous.",
        ),
    },
    "bar": {
        "strong": OptionCard(
            "A bright, straight, elongated band crosses the nucleus, spans a large fraction of the disk, and has clear edges.",
            "Strong bars are global orbital structures in disk galaxies.",
        ),
        "weak": OptionCard(
            "A shorter, fainter, or fuzzier central elongation or oval distortion is present, but not a crisp long band.",
            "Weak bars or oval distortions are milder disk instabilities.",
        ),
        "no": OptionCard(
            "The central region is round or symmetric, or arms emerge directly from the nucleus without a straight central band.",
            "An unbarred disk lacks a dominant elongated central stellar orbit family.",
        ),
    },
    "bulge-size": {
        "dominant": OptionCard(
            "The galaxy is mostly a smooth central spheroidal glow, with disk or arms only faintly visible at the edges.",
            "A high bulge-to-total ratio means the spheroid dominates the visible light.",
        ),
        "large": OptionCard(
            "A large smooth central region rivals the disk, with structure mainly outside it.",
            "Large bulges contain a substantial fraction of the stellar mass.",
        ),
        "moderate": OptionCard(
            "An obvious extended central glow is present, but the disk still dominates the total visible light.",
            "Moderate bulges are intermediate along the disk galaxy sequence.",
        ),
        "small": OptionCard(
            "Only a small central brightening is visible, barely extended beyond a point-like nucleus.",
            "Small bulges or pseudo-bulges contribute little compared with the disk.",
        ),
        "none": OptionCard(
            "No central brightening is visible; disk texture, arms, or clumps continue into the center.",
            "A pure disk can lack a detectable bulge.",
        ),
    },
    "merging": {
        "none": OptionCard(
            "The galaxy is symmetric and undisturbed; nearby objects are separate with no bridge, tail, or distortion.",
            "No visible evidence of a recent tidal interaction.",
        ),
        "minor-disturbance": OptionCard(
            "Subtle lopsidedness, faint shell or stream, slight warp, or weak outer disturbance while the main body remains intact.",
            "Weak or old perturbations can leave low-level tidal features.",
        ),
        "major-disturbance": OptionCard(
            "A single main galaxy has obvious tidal tails, plumes, bridges, strong warps, or heavy asymmetry.",
            "Strong tidal forces can strip stars into tails and bridges.",
        ),
        "merger": OptionCard(
            "Two or more galaxies are actively interacting now: double nuclei, overlapping bodies, shared envelope, or connecting material.",
            "This is a pre-coalescence or coalescing interacting system.",
        ),
    },
    "problem": {
        "star": OptionCard(
            "A point source dominates the cutout, often with a PSF-like core or diffraction spikes.",
            "Foreground stars are not galaxy morphology targets.",
        ),
        "zoom": OptionCard(
            "The target is badly framed, far too small, far too large, or off center for reliable morphology.",
            "Bad framing prevents a meaningful morphology classification.",
        ),
        "artifact": OptionCard(
            "An instrumental or processing artifact dominates the subject.",
            "Image defects should be classified separately from real galaxies.",
        ),
    },
    "artifact": {
        "satellite": OptionCard(
            "A straight bright streak crosses the image.",
            "Satellite trails are moving-object contamination.",
        ),
        "scattered": OptionCard(
            "Broad diffuse gradients or halos from a bright source contaminate the image.",
            "Scattered light can create non-astrophysical background structure.",
        ),
        "diffraction": OptionCard(
            "Long spikes radiate from a bright star.",
            "Diffraction spikes come from telescope optics.",
        ),
        "ray": OptionCard(
            "Tiny sharp dots or short streaks do not match the normal PSF.",
            "Cosmic rays produce compact detector hits.",
        ),
        "saturation": OptionCard(
            "Bleeding columns, blooming, or clipped bright cores appear around a saturated star.",
            "Saturation is detector overexposure.",
        ),
        "other": OptionCard(
            "A clearly non-astrophysical defect is present but does not match the named artifact classes.",
            "Some imaging defects fall outside the common categories.",
        ),
        "ghost": OptionCard(
            "A faint ring or doughnut-shaped reflection is offset from a bright star.",
            "Dichroic ghosts are optical reflections in Euclid imaging.",
        ),
    },
}


def survey_context(dataset: object) -> str:
    return SURVEY_CONTEXTS.get(str(dataset), "")


def format_option_cards(
    tree: GalaxyZooMorphologyTree,
    task_id: str,
    option_map: Mapping[str, str],
    *,
    include_physics: bool,
) -> str:
    cards = OPTION_CARDS.get(task_id, {})
    lines: list[str] = []
    for letter, answer_id in option_map.items():
        label = next((answer.label for answer in tree.get_node(task_id).answers if answer.id == answer_id), answer_id)
        card = cards.get(answer_id)
        if card is None:
            lines.append(f"{letter}. {label}")
            continue
        text = f"{letter}. {label} - {card.pheno}"
        if include_physics and card.phys:
            text += f" Physical grounding: {card.phys}"
        lines.append(text)
    return "\n".join(lines)
