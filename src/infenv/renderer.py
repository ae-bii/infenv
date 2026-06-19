"""Pygame rendering and playable mode."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dataclasses import field

import pygame
import numpy as np

from infenv.registry.objects import get_object_def
from infenv.schema import EntityType, SceneSpec
from infenv.schema import goal_label
from infenv.world import Action, World


TILE = 32
HUD_HEIGHT = 160
BACKGROUND = (20, 22, 28)
FLOOR = (205, 211, 219)
WALL = (49, 56, 66)
ROOM_BORDER = (109, 117, 129)
BALL = (214, 168, 70)
TABLE = (139, 94, 60)
CAN = (168, 173, 179)
BOX = (171, 132, 82)
BOX_OPEN = (196, 162, 106)
GOAL = (99, 179, 124)
SWITCH = (165, 101, 196)
LAVA = (208, 86, 52)
WATER = (70, 128, 218)
BRIDGE = (185, 150, 96)
MOVING_OBSTACLE = (110, 78, 154)
DISTRACTOR = (130, 136, 148)
TEXT = (236, 239, 244)
MUTED = (148, 163, 184)
SUCCESS = (72, 187, 120)
FAILURE = (220, 80, 80)


@dataclass
class PlaySessionResult:
    """Summary of a play session."""

    steps: int
    success: bool
    events: list[str]


@dataclass
class HumanViewer:
    """Persistent viewer for an existing world instance."""

    world: World
    prompt: str
    headless: bool = False
    _screen: pygame.Surface | None = field(init=False, default=None, repr=False)
    _font: pygame.font.Font | None = field(init=False, default=None, repr=False)
    _small_font: pygame.font.Font | None = field(init=False, default=None, repr=False)
    _closed: bool = field(init=False, default=False, repr=False)

    def __post_init__(self) -> None:
        if self.headless and "SDL_VIDEODRIVER" not in os.environ:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()
        pygame.font.init()
        window_size = (self.world.spec.width * TILE, self.world.spec.height * TILE + HUD_HEIGHT)
        self._screen = pygame.display.set_mode(window_size)
        pygame.display.set_caption("infenv")
        self._font = pygame.font.Font(None, 22)
        self._small_font = pygame.font.Font(None, 18)

    def set_world(self, world: World) -> None:
        """Update the world reference being displayed."""
        self.world = world

    def render(self) -> None:
        """Draw the current world state to the window."""
        if self._closed or self._screen is None or self._font is None or self._small_font is None:
            return
        pygame.event.pump()
        _draw_world(self._screen, self.world, self.prompt, self._font, self._small_font)
        pygame.display.flip()

    def close(self) -> None:
        """Close the underlying Pygame resources."""
        if self._closed:
            return
        pygame.display.quit()
        pygame.font.quit()
        pygame.quit()
        self._closed = True


def play_scene(
    spec: SceneSpec,
    prompt: str,
    *,
    headless: bool = False,
    max_frames: int | None = None,
) -> PlaySessionResult:
    """Run a playable Pygame session for a generated scene."""
    if headless and "SDL_VIDEODRIVER" not in os.environ:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    world = World(spec)
    viewer = HumanViewer(world=world, prompt=prompt, headless=headless)
    clock = pygame.time.Clock()

    running = True
    frames = 0

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        world.reset()
                    else:
                        action = _action_from_key(event.key)
                        if action is not None:
                            world.step(action)

            viewer.render()
            clock.tick(30)
            frames += 1

            if max_frames is not None and frames >= max_frames:
                running = False
    finally:
        viewer.close()

    return PlaySessionResult(
        steps=world.step_count,
        success=world.success,
        events=list(world.event_log),
    )


def render_frame(world: World, prompt: str) -> np.ndarray:
    """Render the current world state to an RGB array."""
    if not pygame.get_init():
        pygame.init()
    if not pygame.font.get_init():
        pygame.font.init()

    surface = pygame.Surface((world.spec.width * TILE, world.spec.height * TILE + HUD_HEIGHT))
    font = pygame.font.Font(None, 22)
    small_font = pygame.font.Font(None, 18)
    _draw_world(surface, world, prompt, font, small_font)
    return np.transpose(pygame.surfarray.array3d(surface), (1, 0, 2))


def _draw_world(
    screen: pygame.Surface,
    world: World,
    prompt: str,
    font: pygame.font.Font,
    small_font: pygame.font.Font,
) -> None:
    screen.fill(BACKGROUND)
    if any(obj.type == EntityType.WALL for obj in world.objects.values()):
        _draw_walkable_cells(screen, world)
    else:
        _draw_rooms(screen, world.spec)
    _draw_doors(screen, world)
    _draw_objects(screen, world)
    _draw_agent(screen, world)
    _draw_hud(screen, world, prompt, font, small_font)


def _draw_rooms(screen: pygame.Surface, spec: SceneSpec) -> None:
    for room in spec.rooms:
        x, y, width, height = room.rect
        rect = pygame.Rect(x * TILE, y * TILE, width * TILE, height * TILE)
        pygame.draw.rect(screen, FLOOR, rect)
        pygame.draw.rect(screen, ROOM_BORDER, rect, width=2)

        for py in range(y, y + height):
            _draw_tile_outline(screen, (x, py))
            _draw_tile_outline(screen, (x + width - 1, py))
        for px in range(x, x + width):
            _draw_tile_outline(screen, (px, y))
            _draw_tile_outline(screen, (px, y + height - 1))


def _draw_tile_outline(screen: pygame.Surface, position: tuple[int, int]) -> None:
    rect = pygame.Rect(position[0] * TILE, position[1] * TILE, TILE, TILE)
    pygame.draw.rect(screen, WALL, rect)


def _draw_walkable_cells(screen: pygame.Surface, world: World) -> None:
    for x, y in world.base_walkable_positions:
        rect = pygame.Rect(x * TILE, y * TILE, TILE, TILE)
        pygame.draw.rect(screen, FLOOR, rect)
        pygame.draw.rect(screen, BACKGROUND, rect, width=1)


def _draw_doors(screen: pygame.Surface, world: World) -> None:
    for door in world.doors.values():
        rect = pygame.Rect(door.position[0] * TILE, door.position[1] * TILE, TILE, TILE)
        color = _color_for_named_value(door.color, fallback=(150, 150, 160))
        inset = rect.inflate(-8, -8) if door.open else rect.inflate(-2, -2)
        pygame.draw.rect(screen, color, inset)
        if door.locked:
            pygame.draw.rect(screen, (255, 255, 255), inset, width=2)


def _draw_objects(screen: pygame.Surface, world: World) -> None:
    for obj in world.objects.values():
        if obj.carried or obj.hidden:
            continue

        x, y = obj.position
        rect = pygame.Rect(x * TILE, y * TILE, TILE, TILE)
        center = rect.center

        if obj.type == EntityType.WALL:
            pygame.draw.rect(screen, WALL, rect)
        elif obj.type == EntityType.TABLE:
            pygame.draw.rect(screen, TABLE, rect.inflate(-6, -10), border_radius=4)
        elif obj.type == EntityType.BALL:
            color = _color_for_named_value(obj.color, fallback=BALL)
            pygame.draw.circle(screen, color, center, TILE // 5)
            pygame.draw.circle(screen, (255, 255, 255), (center[0] - 3, center[1] - 3), 2)
        elif obj.type == EntityType.CAN:
            pygame.draw.circle(screen, CAN, center, TILE // 5)
        elif obj.type == EntityType.BOX:
            if bool(obj.state.get("open", False)):
                inset = rect.inflate(-8, -8)
                pygame.draw.rect(screen, BOX_OPEN, inset, width=2, border_radius=4)
                pygame.draw.line(
                    screen,
                    BOX_OPEN,
                    (inset.left + 4, inset.top + 5),
                    (inset.right - 4, inset.top + 5),
                    2,
                )
            else:
                pygame.draw.rect(screen, BOX, rect.inflate(-10, -10), border_radius=4)
        elif obj.type == EntityType.KEY:
            color = _color_for_named_value(obj.color, fallback=(238, 214, 64))
            pygame.draw.circle(screen, color, (center[0] - 4, center[1]), 5, width=2)
            pygame.draw.line(screen, color, (center[0], center[1]), (center[0] + 10, center[1]), 3)
            pygame.draw.line(
                screen,
                color,
                (center[0] + 6, center[1]),
                (center[0] + 6, center[1] + 6),
                2,
            )
        elif obj.type == EntityType.GOAL:
            pygame.draw.rect(screen, GOAL, rect.inflate(-6, -6), width=3, border_radius=4)
        elif obj.type == EntityType.SWITCH:
            pygame.draw.rect(screen, SWITCH, rect.inflate(-12, -12), border_radius=6)
        elif obj.type == EntityType.LAVA:
            pygame.draw.rect(screen, LAVA, rect.inflate(-2, -2), border_radius=2)
            pygame.draw.circle(screen, (245, 183, 69), center, TILE // 8)
        elif obj.type == EntityType.WATER:
            pygame.draw.rect(screen, WATER, rect.inflate(-2, -2), border_radius=2)
            pygame.draw.arc(
                screen,
                (164, 203, 245),
                rect.inflate(-6, -10),
                0.0,
                3.14,
                2,
            )
        elif obj.type == EntityType.BRIDGE:
            pygame.draw.rect(screen, BRIDGE, rect.inflate(-10, -12), border_radius=4)
            pygame.draw.line(
                screen, (230, 214, 183), (rect.left + 6, center[1]), (rect.right - 6, center[1]), 2
            )
        elif obj.type == EntityType.MOVING_OBSTACLE:
            pygame.draw.rect(screen, MOVING_OBSTACLE, rect.inflate(-10, -10), border_radius=4)
            pygame.draw.circle(screen, (232, 234, 240), center, TILE // 8)
        elif obj.type == EntityType.DISTRACTOR:
            pygame.draw.circle(screen, DISTRACTOR, center, TILE // 4)
        else:
            obj_def = get_object_def(obj.type)
            if obj_def is not None:
                color = _color_for_named_value(obj.color, fallback=(190, 190, 190))
                if obj_def.pickupable:
                    pygame.draw.circle(screen, color, center, TILE // 6)
                else:
                    pygame.draw.rect(screen, color, rect.inflate(-10, -10), border_radius=4)


def _draw_agent(screen: pygame.Surface, world: World) -> None:
    center = (
        world.agent_position[0] * TILE + TILE // 2,
        world.agent_position[1] * TILE + TILE // 2,
    )
    pygame.draw.circle(screen, (247, 250, 252), center, TILE // 3)
    pygame.draw.circle(screen, (17, 24, 39), center, TILE // 3, width=2)


def _draw_hud(
    screen: pygame.Surface,
    world: World,
    prompt: str,
    font: pygame.font.Font,
    small_font: pygame.font.Font,
) -> None:
    hud_top = world.spec.height * TILE
    hud_rect = pygame.Rect(0, hud_top, world.spec.width * TILE, HUD_HEIGHT)
    pygame.draw.rect(screen, (15, 18, 24), hud_rect)
    pygame.draw.line(screen, (40, 46, 56), (0, hud_top), (hud_rect.width, hud_top), 1)

    goal_text = goal_label(world.spec.active_goal, world.spec.mission)
    inventory_text = ", ".join(world.inventory) if world.inventory else "empty"
    status_text = (
        "SUCCESS"
        if world.success
        else ("FAILED" if world.failed else ("RUNNING" if not world.done else "DONE"))
    )
    status_color = SUCCESS if world.success else FAILURE if world.failed else MUTED

    status_surface = font.render(status_text, True, status_color)
    prompt_width = max(120, hud_rect.width - status_surface.get_width() - 36)
    prompt_label = _fit_text(prompt, font, prompt_width)

    lines = [
        (font, TEXT, prompt_label, 12),
        (small_font, MUTED, f"Goal: {goal_text}", 40),
        (small_font, MUTED, f"Inventory: {inventory_text}", 62),
        (small_font, MUTED, f"Step count: {world.step_count}", 84),
        (small_font, MUTED, f"Last event: {world.last_event or 'none'}", 106),
    ]
    if world.failed:
        lines.append((small_font, FAILURE, f"Failure: {world.failure_reason or 'unknown'}", 128))
    for current_font, color, label, y in lines:
        screen.blit(current_font.render(label, True, color), (12, hud_top + y))

    right_lines = [
        (font, status_color, status_text, 12),
        (
            small_font,
            MUTED,
            "WASD/Arrows move  E toggle  Space pickup  Q drop  R reset  Esc quit",
            44,
        ),
    ]
    for current_font, color, label, y in right_lines:
        surface = current_font.render(label, True, color)
        screen.blit(surface, (hud_rect.width - surface.get_width() - 12, hud_top + y))


def _action_from_key(key: int) -> Action | None:
    bindings = {
        pygame.K_w: Action.UP,
        pygame.K_UP: Action.UP,
        pygame.K_s: Action.DOWN,
        pygame.K_DOWN: Action.DOWN,
        pygame.K_a: Action.LEFT,
        pygame.K_LEFT: Action.LEFT,
        pygame.K_d: Action.RIGHT,
        pygame.K_RIGHT: Action.RIGHT,
        pygame.K_SPACE: Action.PICKUP,
        pygame.K_q: Action.DROP,
        pygame.K_e: Action.TOGGLE,
    }
    return bindings.get(key)


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _fit_text(text: str, font: pygame.font.Font, max_width: int) -> str:
    if font.size(text)[0] <= max_width:
        return text

    candidate = text
    while candidate and font.size(candidate + "...")[0] > max_width:
        candidate = candidate[:-1]
    return candidate + "..." if candidate else "..."


def _color_for_named_value(
    name: str | None, fallback: tuple[int, int, int]
) -> tuple[int, int, int]:
    if name == "red":
        return (211, 78, 78)
    if name == "blue":
        return (70, 114, 211)
    if name == "green":
        return (66, 168, 102)
    if name == "yellow":
        return (232, 196, 62)
    if name == "purple":
        return (147, 92, 181)
    if name == "grey":
        return (150, 150, 160)
    if name == "orange":
        return (228, 145, 63)
    if name == "brown":
        return (138, 101, 72)
    if name == "pink":
        return (224, 132, 179)
    if name == "white":
        return (236, 236, 236)
    if name == "black":
        return (40, 40, 44)
    return fallback
