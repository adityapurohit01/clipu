"""Content-Aware Editorial Playbook Matrix & Clipu Capability Catalog.

Defines the canonical 8 video ContentDomains, the full inventory of Clipu's visual,
audio, caption, and camera capabilities, and the strict editorial rules mapping each
video domain to what is Allowed, Preferred, Soft-Adapted, or Forbidden.
"""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, Literal, Optional

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from worker.look_presets import LookPresetConfig

ContentDomain = Literal[
    "podcast_talk",
    "educational_explainer",
    "standup_comedy",
    "movie_drama_scene",
    "cartoon_animation",
    "music_video",
    "gaming",
    "vlog_story",
]

VALID_CONTENT_DOMAINS: tuple[str, ...] = (
    "podcast_talk",
    "educational_explainer",
    "standup_comedy",
    "movie_drama_scene",
    "cartoon_animation",
    "music_video",
    "gaming",
    "vlog_story",
)

LEGACY_GENRE_ALIASES: dict[str, ContentDomain] = {
    "podcast": "podcast_talk",
    "podcast_talk": "podcast_talk",
    "talk": "podcast_talk",
    "interview": "podcast_talk",
    "debate": "podcast_talk",
    "educational": "educational_explainer",
    "educational_explainer": "educational_explainer",
    "explainer": "educational_explainer",
    "tutorial": "educational_explainer",
    "science": "educational_explainer",
    "tech": "educational_explainer",
    "comedy": "standup_comedy",
    "standup": "standup_comedy",
    "standup_comedy": "standup_comedy",
    "movie": "movie_drama_scene",
    "drama": "movie_drama_scene",
    "film": "movie_drama_scene",
    "scene": "movie_drama_scene",
    "cinema": "movie_drama_scene",
    "movie_drama_scene": "movie_drama_scene",
    "cartoon": "cartoon_animation",
    "animation": "cartoon_animation",
    "anime": "cartoon_animation",
    "cartoon_animation": "cartoon_animation",
    "music": "music_video",
    "music_video": "music_video",
    "song": "music_video",
    "gaming": "gaming",
    "gameplay": "gaming",
    "vlog": "vlog_story",
    "vlog_story": "vlog_story",
    "story": "vlog_story",
}


def normalize_content_domain(
    raw: str | None,
    *,
    source_category: str = "",
    source_title: str = "",
    is_music: bool = False,
) -> ContentDomain:
    """Resolve raw genre/domain strings and metadata clues to a canonical ContentDomain."""
    if is_music:
        return "music_video"
    key = str(raw or "").strip().lower()
    if key in LEGACY_GENRE_ALIASES:
        # Refine generic "comedy" if title/category strongly signals movie or cartoon
        resolved = LEGACY_GENRE_ALIASES[key]
        if key == "comedy":
            meta = f"{source_category} {source_title}".lower()
            if any(k in meta for k in ("cartoon", "animation", "animated", "anime", "toon")):
                return "cartoon_animation"
            if any(k in meta for k in ("movie", "film", "cinema", "scene", "hera pheri", "bollywood", "hollywood", "episode", "sitcom", "web series")):
                return "movie_drama_scene"
        return resolved

    meta = f"{key} {source_category} {source_title}".lower()
    if any(k in meta for k in ("cartoon", "animation", "animated", "anime", "toon")):
        return "cartoon_animation"
    if any(k in meta for k in ("music", "song", "official video", "mv", "lyrics", "rap")):
        return "music_video"
    if any(k in meta for k in ("movie", "film", "scene", "drama", "cinema", "sitcom", "trailer")):
        return "movie_drama_scene"
    if any(k in meta for k in ("standup", "stand-up", "open mic", "comedy show")):
        return "standup_comedy"
    if any(k in meta for k in ("gam", "esports", "minecraft", "valorant", "fortnite")):
        return "gaming"
    if any(k in meta for k in ("edu", "tutorial", "explainer", "coding", "science", "lecture")):
        return "educational_explainer"
    if any(k in meta for k in ("vlog", "travel", "day in")):
        return "vlog_story"
    return "podcast_talk"


class CapabilitySpec(BaseModel):
    name: str
    category: Literal["mograph", "camera", "layout", "audio", "caption", "matting"]
    description: str
    best_for: str


CLIPU_CAPABILITY_CATALOG: list[CapabilitySpec] = [
    CapabilitySpec(
        name="behind_head_word",
        category="mograph",
        description="Giant 1-2 word typographic accent layered behind speaker silhouette via depth matte.",
        best_for="podcast_talk, educational_explainer, standup_comedy (solo headroom), music_video (rare lyric)",
    ),
    CapabilitySpec(
        name="behind_head_ambient_gfx",
        category="mograph",
        description="Ambient halo glow, subtle gauge, rings, globe, radar, or ribbon wave behind speaker.",
        best_for="podcast_talk, educational_explainer, standup_comedy (subtle halo), music_video (soft rings)",
    ),
    CapabilitySpec(
        name="frosted_glass_card",
        category="mograph",
        description="Frosted glass floating card, phone-frame UI, or A->B flow comparison diagram.",
        best_for="podcast_talk, educational_explainer ONLY (BAN on movies, cartoons, standup, music)",
    ),
    CapabilitySpec(
        name="blurred_pull_quote",
        category="mograph",
        description="Dimmed blurred speaker frame with large highlighted pull quote / title card.",
        best_for="podcast_talk, educational_explainer, music_video (instrumental break only)",
    ),
    CapabilitySpec(
        name="landing_page_card_dive",
        category="mograph",
        description="3D perspective SaaS / Explorer UI card zooming into video frames.",
        best_for="podcast_talk, educational_explainer ONLY (BAN on movies, cartoons, standup, music)",
    ),
    CapabilitySpec(
        name="typing_search_bar",
        category="mograph",
        description="Animated glass search input typing key query words.",
        best_for="educational_explainer, podcast_talk ONLY",
    ),
    CapabilitySpec(
        name="trend_line_cutaway",
        category="mograph",
        description="Animated metric bezier chart cutaway with climbing/falling arrow badge.",
        best_for="educational_explainer, podcast_talk ONLY",
    ),
    CapabilitySpec(
        name="gold_orb_card_fan",
        category="mograph",
        description="Glowing orb fanning up to 6 glass keyword cards around center.",
        best_for="podcast_talk, educational_explainer ONLY",
    ),
    CapabilitySpec(
        name="cursor_button_click",
        category="mograph",
        description="CTA pill clicked by cursor with ripple rings.",
        best_for="educational_explainer, podcast_talk ONLY",
    ),
    CapabilitySpec(
        name="checklist_and_rolling_numbers",
        category="mograph",
        description="Ticked/crossed-out comparison rows and rolling numeric counters.",
        best_for="educational_explainer, podcast_talk ONLY",
    ),
    CapabilitySpec(
        name="chat_phone_avatar_card",
        category="mograph",
        description="Chat bubble / mini message card with speaker avatar.",
        best_for="podcast_talk, vlog_story, educational_explainer ONLY",
    ),
    CapabilitySpec(
        name="sticker_icon_chip",
        category="mograph",
        description="Compact top status pill with vector icon.",
        best_for="educational_explainer, gaming, podcast_talk, vlog_story",
    ),
    CapabilitySpec(
        name="hand_drawn_marks",
        category="mograph",
        description="Trim-path ink circle, double underline, curved arrow, or highlighter swipe.",
        best_for="educational_explainer, vlog_story, cartoon_animation (light reaction emphasis)",
    ),
    CapabilitySpec(
        name="retro_poster_elements",
        category="mograph",
        description="Sunburst/halftone poster backdrops, 3D block headlines, and ink stamps.",
        best_for="retro look preset, faceless explainers",
    ),
    CapabilitySpec(
        name="zoom_punch_in",
        category="camera",
        description="Smooth 1.08x-1.14x reaction push-in on emotional beats or punchlines.",
        best_for="ALL live-action, comedy, movie_drama_scene, cartoon_animation, podcast_talk",
    ),
    CapabilitySpec(
        name="broll_cutaway",
        category="layout",
        description="Brief visual B-roll insert matching spoken nouns/concepts.",
        best_for="podcast_talk, educational_explainer, vlog_story ONLY (BAN on movies, cartoons, standup, music)",
    ),
    CapabilitySpec(
        name="audio_vacuum",
        category="audio",
        description="Short 1.2s-2.0s duck/mute of synthetic background music bed before a punchline.",
        best_for="Only when synthetic background music is added; NEVER on movies, cartoons, standup, music",
    ),
    CapabilitySpec(
        name="jumpcut_and_atempo",
        category="audio",
        description="Remove dead gaps (preserving protected pauses) and optional 1.06x whole-phrase pace.",
        best_for="podcast_talk, educational_explainer, gaming, vlog_story (FORBIDDEN on movies & music)",
    ),
    CapabilitySpec(
        name="portrait_depth_matte",
        category="matting",
        description="Human segmentation (MODNet/BiRefNet) for behind-head typography and light-wrap.",
        best_for="Real human solo/speaker shots ONLY (FORBIDDEN on cartoons & multi-actor cinema scenes)",
    ),
]


class ContentPolicy(BaseModel):
    domain: ContentDomain
    recommended_look_preset: str = "aurora"
    look_adaptation_note: str = ""
    allow_jumpcuts: bool = True
    min_jumpcut_silence_sec: float = 0.55
    allow_whole_phrase_speedup: bool = True
    allow_teaser_swap: bool = True
    allow_dereverb: bool = True
    allow_vocal_denoise: bool = True
    allow_synthetic_music_bed: bool = True
    allow_audio_vacuum: bool = True
    allow_portrait_matting: bool = True
    max_behind_head_words: int = 4
    allow_virtual_studio: bool = True
    allow_cutaways: bool = True
    allow_room_grade: bool = True
    prefer_tight_actor_track: bool = False
    strip_letterbox_bars: bool = True
    hook_bar_policy: Literal["always_if_clear", "kicker_only_if_clear", "off"] = "always_if_clear"
    allowed_mograph_primitives: list[str] = Field(default_factory=list)
    preferred_beats: list[str] = Field(default_factory=list)
    banned_elements: list[str] = Field(default_factory=list)
    sfx_policy: Literal["normal", "sparse_comedy", "playful", "none"] = "normal"
    caption_guidance: str = ""


CONTENT_PLAYBOOK_MATRIX: dict[ContentDomain, ContentPolicy] = {
    "podcast_talk": ContentPolicy(
        domain="podcast_talk",
        recommended_look_preset="aurora",
        look_adaptation_note="Full OrionEdits creator treatment enabled: behind-head depth words, glass/flow cards, pull quotes, teaser hook, and audio vacuum.",
        allow_jumpcuts=True,
        min_jumpcut_silence_sec=0.55,
        allow_whole_phrase_speedup=True,
        allow_teaser_swap=True,
        allow_dereverb=True,
        allow_vocal_denoise=True,
        allow_synthetic_music_bed=True,
        allow_audio_vacuum=True,
        allow_portrait_matting=True,
        max_behind_head_words=4,
        allow_virtual_studio=True,
        allow_cutaways=True,
        allow_room_grade=True,
        prefer_tight_actor_track=True,
        strip_letterbox_bars=True,
        hook_bar_policy="always_if_clear",
        allowed_mograph_primitives=[
            "behind_head_word",
            "behind_head_ambient_gfx",
            "blurred_pull_quote",
            "frosted_glass_card",
            "landing_page_card_dive",
            "typing_search_bar",
            "trend_line_cutaway",
            "gold_orb_card_fan",
            "cursor_button_click",
            "checklist_and_rolling_numbers",
            "chat_phone_avatar_card",
            "sticker_icon_chip",
            "hand_drawn_marks",
            "retro_poster_elements",
        ],
        preferred_beats=["depth_hero", "mograph", "zoom_punch_in", "broll"],
        banned_elements=[],
        sfx_policy="normal",
        caption_guidance="Rhythmic 2-4 word bursts with clean high-contrast accent power words and sparse hook emojis.",
    ),
    "educational_explainer": ContentPolicy(
        domain="educational_explainer",
        recommended_look_preset="layercut",
        look_adaptation_note="Explainer & SaaS breakdowns support charts, search bars, cursor clicks, checklists, and UI card dives.",
        allow_jumpcuts=True,
        min_jumpcut_silence_sec=0.50,
        allow_whole_phrase_speedup=True,
        allow_teaser_swap=True,
        allow_dereverb=True,
        allow_vocal_denoise=True,
        allow_synthetic_music_bed=True,
        allow_audio_vacuum=True,
        allow_portrait_matting=True,
        max_behind_head_words=5,
        allow_virtual_studio=True,
        allow_cutaways=True,
        allow_room_grade=True,
        prefer_tight_actor_track=True,
        strip_letterbox_bars=True,
        hook_bar_policy="always_if_clear",
        allowed_mograph_primitives=[
            "behind_head_word",
            "behind_head_ambient_gfx",
            "blurred_pull_quote",
            "frosted_glass_card",
            "landing_page_card_dive",
            "typing_search_bar",
            "trend_line_cutaway",
            "gold_orb_card_fan",
            "cursor_button_click",
            "checklist_and_rolling_numbers",
            "chat_phone_avatar_card",
            "sticker_icon_chip",
            "hand_drawn_marks",
            "retro_poster_elements",
        ],
        preferred_beats=["mograph", "depth_hero", "broll", "zoom_punch_in"],
        banned_elements=[],
        sfx_policy="normal",
        caption_guidance="Crisp readable phrasing highlighting numbers, frameworks, and key takeaways.",
    ),
    "standup_comedy": ContentPolicy(
        domain="standup_comedy",
        recommended_look_preset="aurora",
        look_adaptation_note="Solo stage comedy: keep room/crowd authenticity, ban SaaS/UI cards & flow charts, protect setup pauses and crowd laughs.",
        allow_jumpcuts=True,
        min_jumpcut_silence_sec=1.40,
        allow_whole_phrase_speedup=False,
        allow_teaser_swap=False,
        allow_dereverb=False,
        allow_vocal_denoise=True,
        allow_synthetic_music_bed=False,
        allow_audio_vacuum=False,
        allow_portrait_matting=True,
        max_behind_head_words=3,
        allow_virtual_studio=False,
        allow_cutaways=False,
        allow_room_grade=True,
        prefer_tight_actor_track=True,
        strip_letterbox_bars=True,
        hook_bar_policy="kicker_only_if_clear",
        allowed_mograph_primitives=["behind_head_word", "behind_head_ambient_gfx"],
        preferred_beats=["zoom_punch_in", "depth_hero"],
        banned_elements=[
            "landing_page_card_dive",
            "frosted_glass_card",
            "flow_comparison",
            "typing_search_bar",
            "trend_line_cutaway",
            "gold_orb_card_fan",
            "cursor_button_click",
            "checklist_and_rolling_numbers",
            "aurora_title_card",
            "blurred_pull_quote",
            "broll_cutaway",
            "synthetic_music_bed",
            "teaser_hook_swap",
            "virtual_studio_swap",
        ],
        sfx_policy="sparse_comedy",
        caption_guidance="Preserve comic delivery rhythm; punchy 2-3 word captions cleanly placed below mic/chest line; never spoil punchline in HookBar.",
    ),
    "movie_drama_scene": ContentPolicy(
        domain="movie_drama_scene",
        recommended_look_preset="classic",
        look_adaptation_note="Scripted cinema / TV comedy / drama scene: preserve acting timing, dialogue, and original soundtrack; strip black letterbox bars and frame active actors tightly; NO SaaS cards, flow charts, jumpcuts, or fake music.",
        allow_jumpcuts=False,
        min_jumpcut_silence_sec=99.0,
        allow_whole_phrase_speedup=False,
        allow_teaser_swap=False,
        allow_dereverb=False,
        allow_vocal_denoise=False,
        allow_synthetic_music_bed=False,
        allow_audio_vacuum=False,
        allow_portrait_matting=False,
        max_behind_head_words=0,
        allow_virtual_studio=False,
        allow_cutaways=False,
        allow_room_grade=True,
        prefer_tight_actor_track=True,
        strip_letterbox_bars=True,
        hook_bar_policy="off",
        allowed_mograph_primitives=[],
        preferred_beats=["zoom_punch_in"],
        banned_elements=[
            "landing_page_card_dive",
            "frosted_glass_card",
            "flow_comparison",
            "typing_search_bar",
            "trend_line_cutaway",
            "gold_orb_card_fan",
            "cursor_button_click",
            "checklist_and_rolling_numbers",
            "chat_phone_avatar_card",
            "aurora_title_card",
            "blurred_pull_quote",
            "broll_cutaway",
            "jumpcuts",
            "teaser_hook_swap",
            "synthetic_music_bed",
            "audio_vacuum",
            "virtual_studio_swap",
            "behind_head_word",
        ],
        sfx_policy="none",
        caption_guidance="Clean, unobtrusive dialogue subtitles honoring scene emotion; minimal color-matched active word highlight; zero emojis or fake UI chrome.",
    ),
    "cartoon_animation": ContentPolicy(
        domain="cartoon_animation",
        recommended_look_preset="classic",
        look_adaptation_note="2D/3D Cartoon or Anime: never run human-only MODNet matting or SaaS UI mockups; use crisp unboxed framing, kinetic reaction punch-ins, and bold comic-pop captions.",
        allow_jumpcuts=True,
        min_jumpcut_silence_sec=1.10,
        allow_whole_phrase_speedup=False,
        allow_teaser_swap=False,
        allow_dereverb=False,
        allow_vocal_denoise=False,
        allow_synthetic_music_bed=False,
        allow_audio_vacuum=False,
        allow_portrait_matting=False,
        max_behind_head_words=0,
        allow_virtual_studio=False,
        allow_cutaways=False,
        allow_room_grade=False,
        prefer_tight_actor_track=True,
        strip_letterbox_bars=True,
        hook_bar_policy="kicker_only_if_clear",
        allowed_mograph_primitives=[],
        preferred_beats=["zoom_punch_in"],
        banned_elements=[
            "portrait_depth_matte",
            "behind_head_word",
            "behind_head_ambient_gfx",
            "landing_page_card_dive",
            "frosted_glass_card",
            "flow_comparison",
            "typing_search_bar",
            "trend_line_cutaway",
            "gold_orb_card_fan",
            "cursor_button_click",
            "checklist_and_rolling_numbers",
            "blurred_pull_quote",
            "broll_cutaway",
            "teaser_hook_swap",
            "synthetic_music_bed",
            "virtual_studio_swap",
        ],
        sfx_policy="playful",
        caption_guidance="High-energy crisp outlined comic dialogue captions that stay clear of character faces.",
    ),
    "music_video": ContentPolicy(
        domain="music_video",
        recommended_look_preset="aurora",
        look_adaptation_note="Song / Music Video: strictly preserve original music & stereo vocal mix (no vocal isolation, no jumpcuts, no synthetic music bed, no SaaS UI cards).",
        allow_jumpcuts=False,
        min_jumpcut_silence_sec=99.0,
        allow_whole_phrase_speedup=False,
        allow_teaser_swap=False,
        allow_dereverb=False,
        allow_vocal_denoise=False,
        allow_synthetic_music_bed=False,
        allow_audio_vacuum=False,
        allow_portrait_matting=True,
        max_behind_head_words=2,
        allow_virtual_studio=False,
        allow_cutaways=False,
        allow_room_grade=True,
        prefer_tight_actor_track=True,
        strip_letterbox_bars=True,
        hook_bar_policy="off",
        allowed_mograph_primitives=["behind_head_word", "behind_head_ambient_gfx", "blurred_pull_quote"],
        preferred_beats=["depth_hero", "zoom_punch_in"],
        banned_elements=[
            "landing_page_card_dive",
            "frosted_glass_card",
            "flow_comparison",
            "typing_search_bar",
            "trend_line_cutaway",
            "gold_orb_card_fan",
            "cursor_button_click",
            "checklist_and_rolling_numbers",
            "chat_phone_avatar_card",
            "aurora_title_card",
            "broll_cutaway",
            "jumpcuts",
            "teaser_hook_swap",
            "synthetic_music_bed",
            "audio_vacuum",
            "vocal_denoise",
            "virtual_studio_swap",
        ],
        sfx_policy="none",
        caption_guidance="Sleek 1-line lyric presentation synced tightly to vocal cadence; no UI cards or cluttered emojis.",
    ),
    "gaming": ContentPolicy(
        domain="gaming",
        recommended_look_preset="classic",
        look_adaptation_note="Gameplay + webcam: keep facecam & gameplay clean, allow crisp kill/clutch chips at top HUD.",
        allow_jumpcuts=True,
        min_jumpcut_silence_sec=0.80,
        allow_whole_phrase_speedup=False,
        allow_teaser_swap=True,
        allow_dereverb=False,
        allow_vocal_denoise=True,
        allow_synthetic_music_bed=False,
        allow_audio_vacuum=False,
        allow_portrait_matting=False,
        max_behind_head_words=0,
        allow_virtual_studio=False,
        allow_cutaways=False,
        allow_room_grade=False,
        prefer_tight_actor_track=False,
        strip_letterbox_bars=True,
        hook_bar_policy="kicker_only_if_clear",
        allowed_mograph_primitives=["sticker_icon_chip"],
        preferred_beats=["zoom_punch_in", "mograph"],
        banned_elements=["virtual_studio_swap", "behind_head_word"],
        sfx_policy="normal",
        caption_guidance="Seam-placed punchy gaming captions clear of webcam and bottom HUD.",
    ),
    "vlog_story": ContentPolicy(
        domain="vlog_story",
        recommended_look_preset="aurora",
        look_adaptation_note="Storytelling / IRL Vlog: natural ambient warmth, reaction punch-ins, hand-drawn highlights, selective pull quotes or chat cards.",
        allow_jumpcuts=True,
        min_jumpcut_silence_sec=0.65,
        allow_whole_phrase_speedup=False,
        allow_teaser_swap=True,
        allow_dereverb=True,
        allow_vocal_denoise=True,
        allow_synthetic_music_bed=True,
        allow_audio_vacuum=True,
        allow_portrait_matting=True,
        max_behind_head_words=3,
        allow_virtual_studio=False,
        allow_cutaways=True,
        allow_room_grade=True,
        prefer_tight_actor_track=True,
        strip_letterbox_bars=True,
        hook_bar_policy="always_if_clear",
        allowed_mograph_primitives=[
            "behind_head_word",
            "behind_head_ambient_gfx",
            "blurred_pull_quote",
            "chat_phone_avatar_card",
            "sticker_icon_chip",
            "hand_drawn_marks",
        ],
        preferred_beats=["zoom_punch_in", "depth_hero", "broll", "mograph"],
        banned_elements=["landing_page_card_dive", "flow_comparison", "virtual_studio_swap"],
        sfx_policy="normal",
        caption_guidance="Conversational clean story captions highlighting key emotions and turning points.",
    ),
}


def get_content_policy(domain_or_genre: str | None) -> ContentPolicy:
    """Return the immutable editorial policy for any ContentDomain or legacy genre alias."""
    domain = normalize_content_domain(domain_or_genre)
    return CONTENT_PLAYBOOK_MATRIX.get(domain, CONTENT_PLAYBOOK_MATRIX["podcast_talk"])


def adapt_look_to_policy(look: LookPresetConfig, policy: ContentPolicy) -> LookPresetConfig:
    """Adapt any user-chosen LookPresetConfig so its colors/captions stay intact while domain bans are strictly enforced."""
    data = deepcopy(look.model_dump())
    allowed_set = set(policy.allowed_mograph_primitives)
    orig_prims = list(data["mograph"].get("allowed_primitives") or [])
    filtered_prims = [p for p in orig_prims if p in allowed_set]
    data["mograph"]["allowed_primitives"] = filtered_prims
    data["mograph"]["max_behind_head_beats"] = min(
        int(data["mograph"].get("max_behind_head_beats", 3)),
        int(policy.max_behind_head_words),
    )
    data["mograph"]["enable_cutaways"] = bool(
        data["mograph"].get("enable_cutaways", True) and policy.allow_cutaways and len(filtered_prims) > 0
    )
    if not policy.allow_cutaways:
        data["allows_cutaways"] = False
    if not policy.allow_portrait_matting or policy.max_behind_head_words <= 0:
        data["matting_requirement"] = "none"
    if not policy.allow_virtual_studio and data["room_grade"].get("mode") == "virtual_studio":
        data["room_grade"]["mode"] = "grade_tint" if policy.allow_room_grade else "original"
    if not policy.allow_room_grade:
        data["room_grade"]["mode"] = "original"
        data["room_grade"]["tint_strength"] = 0.0
        data["room_grade"]["warm_grade"] = 0.0
    if not policy.allow_whole_phrase_speedup:
        data["audio_pace"]["mode"] = "normal"
        data["audio_pace"]["speed_factor"] = 1.0
    if not policy.allow_synthetic_music_bed:
        data["audio_pace"]["default_music_mood"] = "none"
    if not policy.allow_audio_vacuum:
        data["audio_pace"]["enable_audio_vacuum"] = False
    return type(look).model_validate(data)


def build_agent_capability_brief(
    policy: ContentPolicy,
    look: LookPresetConfig,
    agent_role: str = "rhythm",
) -> str:
    """Build a crisp prompt block telling an agent what Clipu can do AND what rules bind this video domain."""
    allowed_set = set(policy.allowed_mograph_primitives)
    look_set = set(look.mograph.allowed_primitives)
    effective_prims = [p for p in policy.allowed_mograph_primitives if not look_set or p in look_set]
    if not effective_prims and not look_set:
        effective_prims = list(policy.allowed_mograph_primitives)

    allowed_caps = [
        f"- {c.name} ({c.category}): {c.description}"
        for c in CLIPU_CAPABILITY_CATALOG
        if (c.category != "mograph" or c.name in allowed_set)
        and c.name not in set(policy.banned_elements)
    ]
    banned_str = ", ".join(policy.banned_elements) if policy.banned_elements else "none"
    eff_str = ", ".join(effective_prims) if effective_prims else "NONE (use clean zoom_punch_in framing beats only)"

    role_note = ""
    if agent_role == "rhythm":
        role_note = (
            f"Allowed Beat Types: {policy.preferred_beats}\n"
            f"Effective Mograph Primitives for this clip: {eff_str}\n"
            f"Max behind-head words: {policy.max_behind_head_words} | Cutaways allowed: {policy.allow_cutaways}\n"
        )
    elif agent_role == "caption":
        role_note = f"Caption Guidance: {policy.caption_guidance}\n"
    elif agent_role == "sound":
        role_note = (
            f"Synthetic Music Bed Allowed: {policy.allow_synthetic_music_bed} | "
            f"Audio Vacuum Allowed: {policy.allow_audio_vacuum} | SFX Policy: {policy.sfx_policy}\n"
        )
    elif agent_role == "hook":
        role_note = (
            f"Teaser Hook Swap Allowed: {policy.allow_teaser_swap} | "
            f"HookBar Policy: {policy.hook_bar_policy}\n"
        )

    return (
        f"CONTENT DOMAIN: {policy.domain}\n"
        f"EDITORIAL RULE: {policy.look_adaptation_note}\n"
        f"{role_note}"
        f"STRICTLY BANNED FOR THIS DOMAIN (NEVER USE): {banned_str}\n"
        f"AVAILABLE CLIPU CAPABILITIES FOR THIS DOMAIN:\n" + "\n".join(allowed_caps)
    )


def summarize_effective_capabilities(policy: ContentPolicy, look: LookPresetConfig) -> list[str]:
    """Return sorted human-readable capability flags persisted onto ClipEDL."""
    caps: list[str] = []
    if policy.allow_jumpcuts:
        caps.append("jumpcuts")
    if policy.allow_teaser_swap:
        caps.append("teaser_swap")
    if policy.allow_portrait_matting and look.matting_requirement != "none":
        caps.append(f"matting:{look.matting_requirement}")
    if policy.allow_virtual_studio and look.room_grade.mode == "virtual_studio":
        caps.append("virtual_studio")
    if policy.allow_cutaways:
        caps.append("cutaways")
    if policy.allow_synthetic_music_bed:
        caps.append("music_bed")
    if policy.allow_audio_vacuum:
        caps.append("audio_vacuum")
    if policy.strip_letterbox_bars:
        caps.append("strip_letterbox")
    for p in look.mograph.allowed_primitives:
        if p in policy.allowed_mograph_primitives:
            caps.append(f"mograph:{p}")
    return caps
