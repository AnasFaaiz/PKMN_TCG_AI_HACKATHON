"""Rule-based decision policy for the Pokemon TCG battle agent.

Replaces uniformly-random option selection with heuristics tailored to the
most common/impactful SelectContext values. Contexts without a bespoke
handler fall back to a deterministic default (never random) so behavior
stays reproducible, and any unexpected error or unhandled enum value
(new SelectContext/LogType values may be added during the competition,
per cg/api.py's docstrings) safely degrades to that same default instead
of crashing the agent mid-match.
"""

import random

from cg.api import (
    AreaType,
    CardType,
    OptionType,
    SelectContext,
    SelectType,
    all_attack,
    all_card_data,
)

CARD_BY_ID = {c.cardId: c for c in all_card_data()}
ATTACK_BY_ID = {a.attackId: a for a in all_attack()}


# region Generic helpers

def _default_indices(select) -> list[int]:
    """Deterministically pick the first minCount options."""
    n = len(select.option)
    k = min(select.minCount, n)
    return list(range(k))


def _clip(indices: list[int], select) -> list[int]:
    n = len(select.option)
    seen: list[int] = []
    for i in indices:
        if i is not None and 0 <= i < n and i not in seen:
            seen.append(i)
    if len(seen) < select.minCount:
        for i in range(n):
            if i not in seen:
                seen.append(i)
            if len(seen) >= select.minCount:
                break
    if len(seen) > select.maxCount:
        seen = seen[: select.maxCount]
    return seen


def _resolve(state, area, index, player_index):
    """Resolve an Option's area/index reference to the underlying Card/Pokemon."""
    if area is None or index is None:
        return None
    pi = player_index if player_index is not None else state.yourIndex
    try:
        player = state.players[pi]
        if area == AreaType.HAND:
            return player.hand[index] if player.hand else None
        if area == AreaType.ACTIVE:
            return player.active[index] if index < len(player.active) else None
        if area == AreaType.BENCH:
            return player.bench[index]
        if area == AreaType.DISCARD:
            return player.discard[index]
        if area == AreaType.PRIZE:
            return player.prize[index]
        if area == AreaType.STADIUM:
            return state.stadium[index]
    except (IndexError, TypeError):
        return None
    return None


def _resolve_option_card(state, opt):
    if opt.type in (OptionType.TOOL_CARD, OptionType.ENERGY_CARD, OptionType.ENERGY):
        pk = _resolve(state, opt.area, opt.index, opt.playerIndex)
        if pk is None:
            return None
        if opt.type == OptionType.TOOL_CARD and opt.toolIndex is not None and opt.toolIndex < len(pk.tools):
            return pk.tools[opt.toolIndex]
        if opt.type in (OptionType.ENERGY_CARD, OptionType.ENERGY) and opt.energyIndex is not None and opt.energyIndex < len(pk.energyCards):
            return pk.energyCards[opt.energyIndex]
        return None
    return _resolve(state, opt.area, opt.index, opt.playerIndex)


def can_pay(attached_energies: list, required: list) -> bool:
    """Whether a Pokemon's attached energies can pay an attack's cost."""
    from collections import Counter
    from cg.api import EnergyType

    avail = Counter(attached_energies)
    colorless_needed = 0
    colored_needed = []
    for req in required:
        if req == EnergyType.COLORLESS:
            colorless_needed += 1
        else:
            colored_needed.append(req)
    for req in colored_needed:
        if avail[req] > 0:
            avail[req] -= 1
        elif avail[EnergyType.RAINBOW] > 0:
            avail[EnergyType.RAINBOW] -= 1
        elif req in (EnergyType.PSYCHIC, EnergyType.DARKNESS) and avail[EnergyType.TEAM_ROCKET] > 0:
            avail[EnergyType.TEAM_ROCKET] -= 1
        else:
            return False
    return sum(avail.values()) >= colorless_needed


def effective_damage(attacker_card, attack, defender_card) -> int:
    dmg = attack.damage
    if defender_card is not None:
        if defender_card.weakness is not None and defender_card.weakness == attacker_card.energyType:
            dmg *= 2
        if defender_card.resistance is not None and defender_card.resistance == attacker_card.energyType:
            dmg = max(0, dmg - 30)
    return dmg

# endregion Generic helpers


# region MAIN

def _hand_card(you, index):
    if you.hand is None or index is None or index >= len(you.hand):
        return None
    return CARD_BY_ID.get(you.hand[index].id)


def _has_better_bench(you, active) -> bool:
    return any(p.hp > active.hp for p in you.bench)


def _score_main_option(opt, you, opp_active, opp_card) -> float:
    t = opt.type
    if t == OptionType.EVOLVE:
        return 100
    if t == OptionType.ATTACH:
        return 80
    if t == OptionType.ABILITY:
        return 78
    if t == OptionType.PLAY:
        card = _hand_card(you, opt.index)
        if card is None:
            return 60
        ct = card.cardType
        if ct == CardType.SUPPORTER:
            return 88
        if ct == CardType.ITEM:
            return 75
        if ct == CardType.STADIUM:
            return 55
        if ct == CardType.POKEMON:
            return 70
        return 60
    if t == OptionType.ATTACK:
        if opt.attackId is None:
            return 50
        atk = ATTACK_BY_ID.get(opt.attackId)
        if atk is None:
            return 50
        active = you.active[0] if you.active else None
        attacker_card = CARD_BY_ID.get(active.id) if active else None
        dmg = effective_damage(attacker_card, atk, opp_card) if attacker_card else atk.damage
        if opp_active is not None and dmg >= opp_active.hp:
            return 1000
        return 50 + min(dmg / 5, 30)
    if t == OptionType.RETREAT:
        active = you.active[0] if you.active else None
        if active and active.maxHp and active.hp / active.maxHp < 0.3 and _has_better_bench(you, active):
            return 65
        return 15
    if t == OptionType.DISCARD:
        return 10
    if t == OptionType.END:
        return 5
    return 40


def _handle_main(obs) -> list[int]:
    select = obs.select
    state = obs.current
    you = state.players[state.yourIndex]
    opp = state.players[1 - state.yourIndex]
    opp_active = opp.active[0] if opp.active else None
    opp_card = CARD_BY_ID.get(opp_active.id) if opp_active else None

    best_i, best_score = None, float("-inf")
    for i, opt in enumerate(select.option):
        score = _score_main_option(opt, you, opp_active, opp_card)
        if score > best_score:
            best_i, best_score = i, score
    return [best_i] if best_i is not None else _default_indices(select)

# endregion MAIN


# region ATTACK selection (context ATTACK, outside the MAIN menu)

def _handle_attack_select(obs) -> list[int]:
    select = obs.select
    state = obs.current
    you = state.players[state.yourIndex]
    opp = state.players[1 - state.yourIndex]
    opp_active = opp.active[0] if opp.active else None
    opp_card = CARD_BY_ID.get(opp_active.id) if opp_active else None
    active = you.active[0] if you.active else None
    attacker_card = CARD_BY_ID.get(active.id) if active else None

    best_i, best_dmg = None, -1
    lethal_i, lethal_dmg = None, -1
    for i, opt in enumerate(select.option):
        if opt.attackId is None:
            continue
        atk = ATTACK_BY_ID.get(opt.attackId)
        if atk is None:
            continue
        dmg = effective_damage(attacker_card, atk, opp_card) if attacker_card else atk.damage
        if dmg > best_dmg:
            best_i, best_dmg = i, dmg
        if opp_active is not None and dmg >= opp_active.hp and dmg > lethal_dmg:
            lethal_i, lethal_dmg = i, dmg
    if lethal_i is not None:
        return [lethal_i]
    return [best_i] if best_i is not None else _default_indices(select)

# endregion ATTACK selection


# region Setup

def _handle_setup_active(obs) -> list[int]:
    select = obs.select
    state = obs.current
    best_i, best_hp = None, -1
    for i, opt in enumerate(select.option):
        card = _resolve(state, opt.area, opt.index, opt.playerIndex)
        cd = CARD_BY_ID.get(card.id) if card else None
        hp = cd.hp if cd and cd.hp else 0
        if hp > best_hp:
            best_i, best_hp = i, hp
    return [best_i] if best_i is not None else _default_indices(select)


def _handle_setup_bench(obs) -> list[int]:
    select = obs.select
    n = len(select.option)
    return list(range(min(n, select.maxCount)))

# endregion Setup


# region Switch / retreat target

def _handle_switch(obs) -> list[int]:
    select = obs.select
    state = obs.current
    best_i, best_hp = None, -1
    for i, opt in enumerate(select.option):
        pk = _resolve(state, opt.area, opt.index, opt.playerIndex)
        hp = getattr(pk, "hp", None)
        if hp is not None and hp > best_hp:
            best_i, best_hp = i, hp
    return [best_i] if best_i is not None else _default_indices(select)

# endregion Switch / retreat target


# region Discard

def _card_value(cd) -> int:
    if cd is None:
        return 5
    if cd.cardType == CardType.BASIC_ENERGY:
        return 1
    if cd.cardType == CardType.SPECIAL_ENERGY:
        return 4
    if cd.cardType == CardType.ITEM:
        return 5
    if cd.cardType == CardType.TOOL:
        return 6
    if cd.cardType == CardType.STADIUM:
        return 5
    if cd.cardType == CardType.POKEMON:
        return 7 + (2 if cd.ex or cd.megaEx else 0)
    if cd.cardType == CardType.SUPPORTER:
        return 9
    if cd.aceSpec:
        return 10
    return 5


def _handle_discard(obs) -> list[int]:
    select = obs.select
    state = obs.current
    scored = []
    for i, opt in enumerate(select.option):
        card = _resolve_option_card(state, opt)
        cd = CARD_BY_ID.get(card.id) if card else None
        scored.append((_card_value(cd), i))
    scored.sort(key=lambda x: x[0])
    k = max(select.minCount, min(select.maxCount, 1))
    return [i for _, i in scored[:k]]

# endregion Discard


# region Heal / damage targeting

def _handle_heal(obs) -> list[int]:
    select = obs.select
    state = obs.current
    best_i, best_missing = None, -1
    for i, opt in enumerate(select.option):
        pk = _resolve(state, opt.area, opt.index, opt.playerIndex)
        if pk is None or not hasattr(pk, "hp"):
            continue
        missing = (pk.maxHp or 0) - pk.hp
        if missing > best_missing:
            best_i, best_missing = i, missing
    return [best_i] if best_i is not None else _default_indices(select)


def _handle_damage_target(obs) -> list[int]:
    select = obs.select
    state = obs.current
    best_i, best_hp = None, float("inf")
    for i, opt in enumerate(select.option):
        pk = _resolve(state, opt.area, opt.index, opt.playerIndex)
        if pk is None or not hasattr(pk, "hp"):
            continue
        if pk.hp < best_hp:
            best_i, best_hp = i, pk.hp
    return [best_i] if best_i is not None else _default_indices(select)

# endregion Heal / damage targeting


# region Yes/No

def _yes_no(obs, want_yes: bool) -> list[int]:
    select = obs.select
    for i, opt in enumerate(select.option):
        if want_yes and opt.type == OptionType.YES:
            return [i]
        if not want_yes and opt.type == OptionType.NO:
            return [i]
    return _default_indices(select)


def _handle_mulligan(obs) -> list[int]:
    state = obs.current
    you = state.players[state.yourIndex]
    has_basic = bool(you.hand) and any(
        CARD_BY_ID.get(c.id) and CARD_BY_ID[c.id].basic for c in you.hand
    )
    return _yes_no(obs, want_yes=not has_basic)

# endregion Yes/No


# TODO: the following SelectContext values are not covered by a bespoke
# handler yet and use the deterministic generic fallback: SETUP_ACTIVE_POKEMON
# variants are covered, but SWITCH_ENERGY, SWITCH_ENERGY_CARD, LOOK,
# EFFECT_TARGET, TO_HAND, TO_HAND_ENERGY, TO_DECK, TO_DECK_ENERGY,
# TO_DECK_BOTTOM, TO_PRIZE, NOT_MOVE, EVOLVES_FROM, EVOLVES_TO, DEVOLVE,
# ATTACH_FROM, ATTACH_TO, DETACH_FROM, SKILL_ORDER, DISABLE_ATTACK, EVOLVE,
# DRAW_COUNT, DAMAGE_COUNTER_COUNT, REMOVE_DAMAGE_COUNTER_COUNT,
# AFFECT_SPECIAL_CONDITION, RECOVER_SPECIAL_CONDITION.
_CONTEXT_HANDLERS = {
    SelectContext.MAIN: _handle_main,
    SelectContext.SETUP_ACTIVE_POKEMON: _handle_setup_active,
    SelectContext.SETUP_BENCH_POKEMON: _handle_setup_bench,
    SelectContext.SWITCH: _handle_switch,
    SelectContext.TO_ACTIVE: _handle_switch,
    SelectContext.DISCARD: _handle_discard,
    SelectContext.DISCARD_ENERGY_CARD: _handle_discard,
    SelectContext.DISCARD_TOOL_CARD: _handle_discard,
    SelectContext.DISCARD_CARD_OR_ATTACHED_CARD: _handle_discard,
    SelectContext.DISCARD_ENERGY: _handle_discard,
    SelectContext.HEAL: _handle_heal,
    SelectContext.REMOVE_DAMAGE_COUNTER: _handle_heal,
    SelectContext.DAMAGE: _handle_damage_target,
    SelectContext.DAMAGE_COUNTER: _handle_damage_target,
    SelectContext.DAMAGE_COUNTER_ANY: _handle_damage_target,
    SelectContext.ATTACK: _handle_attack_select,
    SelectContext.IS_FIRST: lambda obs: _yes_no(obs, True),
    SelectContext.MULLIGAN: _handle_mulligan,
    SelectContext.ACTIVATE: lambda obs: _yes_no(obs, True),
    SelectContext.FIRST_EFFECT: lambda obs: _yes_no(obs, True),
    SelectContext.MORE_DEVOLVE: lambda obs: _yes_no(obs, False),
    SelectContext.COIN_HEAD: lambda obs: _yes_no(obs, True),
}


def choose_action(obs) -> list[int]:
    """Choose option indices for obs.select using rule-based heuristics.

    Never crashes: any handler error or unhandled/new SelectContext value
    falls back to a deterministic default selection.
    """
    select = obs.select
    try:
        handler = _CONTEXT_HANDLERS.get(select.context)
        if handler is None and select.type == SelectType.YES_NO:
            handler = lambda o: _yes_no(o, True)
        if handler is None:
            handler = _default_indices
        result = handler(obs)
    except Exception:
        result = _default_indices(select)
    return _clip(result, select)


def random_action(obs) -> list[int]:
    """Baseline uniformly-random policy, kept for A/B benchmarking."""
    return random.sample(list(range(len(obs.select.option))), obs.select.maxCount)
