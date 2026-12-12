"""
fine_tune_v2/families_multi.py -- multi-part request families
(TRAINING_SPEC.md §6), for decomposition, nesting (D4), roll-ups and the
executor rows inside them.

A scenario is a tree of Parts. A leaf Part has the executor's gold REPORT; a
decomposer Part has pieces (a three-level family nests one more decomposer).
Each Part's `text` is the request's own clause, so a child task restates its
part in the request's words and figures (TRAINING_SPEC §7.2).

A leaf REPORT's FIRST sentence carries the decision and its working inline and
fits in 140 characters: a decomposer only ever sees that much of a child's
result (Orchestrator.CHILD_EXCERPT_CHARS), so roll-ups are built from first
sentences only. Prose for parts no solver writes comes from banks (D3: no
teacher model) and contains no figures of its own.
"""
from dataclasses import dataclass, field
from typing import Optional

from families_single import comma, fnum, pick, SHOW_HELPER


@dataclass
class Part:
    label: str
    text: str                        # the request's clause for this part
    deps: list = field(default_factory=list)
    role: str = "executor"           # "executor" | "decomposer"
    report: Optional[str] = None     # leaf gold REPORT (first sentence <= 140 chars)
    pieces: list = field(default_factory=list)   # [Part] for a decomposer
    code: Optional[str] = None       # E2 program for a computed leaf
    printed: Optional[str] = None    # what that program prints
    after_tool: Optional[str] = None  # E3 REPORT using the printed value
    estimate: bool = False           # E4: the report rests on a labelled estimate
    wrong: Optional[tuple] = None    # (wrong report, critique) for E6
    keywords: tuple = ()             # requirement filter for executors
    answer_value: object = None      # explicit solver key (float, list, or label) for score_eval
    answer_kind: Optional[str] = None  # "value" | "values" | "label" | None (prose-only)

    @property
    def final_report(self):
        """The leaf's last REPORT: the direct one, or the one after its tool."""
        return self.report or self.after_tool

    @property
    def summary(self):
        """What a parent decomposer can see of this child's result: the first
        sentence of a leaf's REPORT, or of a decomposer child's own roll-up,
        prefixed by the part it covered (the YOUR SUBTASKS line names it)."""
        if self.role == "decomposer":
            head = first_sentence(rollup(self.pieces))
            rest = [p.label for p in self.pieces[1:]]
            if rest:
                # The excerpt shows only the first piece's result; the others
                # are named as done, with no figures, so none goes missing silently.
                head += f" The {' and '.join(rest)} {'is' if len(rest) == 1 else 'are'} done too."
            return head
        return first_sentence(self.final_report)


@dataclass
class Multi:
    family: str
    domain: str
    request: str
    parts: list
    requirements: list               # phaser-style constraint lines
    figures: dict = field(default_factory=dict)

    def leaves(self):
        out = []

        def walk(ps):
            for p in ps:
                if p.role == "decomposer":
                    walk(p.pieces)
                else:
                    out.append(p)
        walk(self.parts)
        return out

    def decomposers(self):
        out = []

        def walk(ps, gen):
            for p in ps:
                if p.role == "decomposer":
                    out.append((p, gen))
                    walk(p.pieces, gen + 1)
        walk(self.parts, 1)
        return out


def first_sentence(text):
    if not text:
        return None
    head = text.split(". ")[0].strip()
    return head if head.endswith(".") else head + "."


def rollup(parts):
    """A decomposer's gold roll-up: one sentence per child, each the first
    sentence of that child's result (what the excerpt shows) -- no new
    figures, nothing solved that a child did not solve."""
    return " ".join(p.summary for p in parts)


# --------------------------------------------------------------- prose banks

ILLNESS = [
    "The {leader} of the ill {member}'s group stays with them and contacts a local doctor. The other groups continue with their own {leader}s, and the family is told the same day.",
    "If a {member} falls ill, their group's {leader} takes them to the nearest clinic. The rest of that group joins another group until the {leader} returns, and the family is informed.",
    "An ill {member} rests with their {leader} while a doctor is called. The remaining groups keep to the plan under their own {leader}s, and the family is contacted at once.",
    "The ill {member} is cared for by their own {leader}, who arranges medical help. Their group merges with a neighbouring group meanwhile, and the family is called.",
    "Their {leader} stays with the ill {member} and gets medical advice; the other {leader}s carry on with their groups. The family is informed before the end of the day.",
    "A {member} who falls ill is accompanied by their {leader} to a doctor. The other groups continue, and the {leader} updates the family by phone.",
]
ROLLBACK = [
    "Keep the old {srv} read-only until the copy is verified. If checks fail, point the application back to the old {srv} and investigate before retrying.",
    "Take a full backup before the cutover and keep the old {srv} running. If verification fails, switch traffic back and repeat the copy later.",
    "Freeze writes on the old {srv}, copy, then verify row counts. If any check fails, re-enable the old {srv} and abandon the cutover for that window.",
    "Leave the source {srv} untouched during the copy. On a failed check, redirect the application back to it and schedule a new window.",
    "Snapshot the source {srv} first. If verification fails, restore service from the old {srv} and keep the snapshot for the retry.",
    "Run the old and new {srv} side by side until checks pass. On failure, keep serving from the old one and roll the cutover back.",
]
NOTIFY = [
    "Email every {team} client the new address a week before the move, and update the website and invoices on moving day.",
    "Send {team} clients a short notice with the new address and moving date, then update letterheads and the website.",
    "Tell {team} clients by email and phone about the new address, and change the address on invoices and the website.",
    "Write to all {team} clients with the new address and effective date, and update every listing showing the old one.",
    "Notify {team} clients of the new address in writing, and update the website, signatures and billing template on moving day.",
    "Send each {team} client the new address and effective date, and correct the address on the website and invoices.",
]
PACKING = [
    "Pack each {team} desk's equipment in its own labelled crate, with the owner's name and new desk number on the label.",
    "Label every {team} crate with its owner and destination desk, and pack cables in bags taped to their devices.",
    "Give each {team} member a crate labelled with name and new desk, keeping shared gear in separate marked crates.",
    "Pack and label {team} equipment per desk, listing the contents on each crate for checking on arrival.",
    "Use one labelled crate per {team} person marked with the new desk, and pack shared items separately.",
    "Pack {team} equipment desk by desk into crates labelled with owner and new location, listing fragile items on top.",
]
NETWORK = [
    "Check that every {team} desk has a working network port, wireless reaches the whole floor, and the printer responds.",
    "Test each {team} desk's wired connection, confirm wireless coverage, and verify printers and shared drives before staff arrive.",
    "Confirm internet access for the {team}, label each desk's network port, and test the printer and meeting room.",
    "Verify the {team} router and switches, test every port, and check wireless reach across meeting rooms.",
    "Check the checklist for the {team}: internet line live, desk ports tested, wireless verified, printer and shared drives working.",
    "Before moving day, test the {team} internet connection, every desk port and wireless, and confirm shared printers respond.",
]
PRESS = [
    "The {prod} press note announces the launch, its price and release date, with one quote and a media contact.",
    "Write a one-page {prod} release announcing the launch, main benefit, price, and press contact.",
    "The {prod} press note states what it does, its price and sale date, with a brief quote and contact details.",
    "Draft a short {prod} press note giving the price, launch date, key customer benefit, and media contact.",
    "Announce the {prod} launch in a concise release covering purpose, price, availability date and interview contact.",
    "A short {prod} release states the product summary, price, launch date and press contact details.",
]
FLYER = [
    "The {prod} flyer shows the product name, one image, the price and the launch date, with the venue at the bottom.",
    "Design a single-page {prod} flyer with the product summary, price, event date and venue, and a clear headline.",
    "The {prod} flyer carries a headline, product photo, price and launch details in bold type.",
    "Make a {prod} flyer with its name, a picture, the price and where and when the launch happens.",
    "Lay out a {prod} flyer with one image, the product name, price and launch date and venue.",
    "A one-page {prod} flyer gives the headline, product photo, price and launch event details.",
]
ROTA = [
    "Rotate the families through the weekdays in a fixed order so each family waters on the same day every week.",
    "Assign families to days in turn and post the rota at the gate, swapping only by mutual agreement.",
    "List the families in order and give each pair a watering day, repeating the cycle each week.",
    "Pair the families and give each pair a fixed watering day kept consistent every week.",
    "Set a weekly rota in which each family's day stays fixed, with any swaps noted on the shed board.",
    "Put the families in a repeating cycle so every family waters on a regular day each week.",
    "Schedule each family on a fixed weekday on the garden board, rotating trades only when both agree.",
    "Give every family a recurring weekday slot on the shed roster, keeping the cycle unchanged each week.",
]

WELCOME = [
    "Welcome to the {name}. Badges are at the front desk, sessions start on time, and coffee is served in the breaks.",
    "Thank you for joining the {name}. Collect your badge at registration, check your room, and enjoy coffee between sessions.",
    "A warm welcome to all {name} attendees and speakers. Your badge shows your room; please arrive slightly early.",
    "We are glad you are at the {name}. Pick up your badge, check the board for rooms, and join us for coffee.",
    "Welcome to the {name}. Registration has your badge, the timetable lists each room, and coffee runs all day.",
    "Hello and welcome to the {name}. Collect your badge, follow the signs to your room, and meet speakers in breaks.",
]
DOWNTIME = [
    "Machines at the {plant} will be serviced one at a time during posted slots; please plan work around the timetable.",
    "Maintenance at the {plant} runs this month. Each machine stops only during its posted slot, so check before scheduling runs.",
    "Planned {plant} service is under way. Expect each machine offline only during its slot, and notify the duty technician of issues.",
    "Machines at the {plant} are serviced in turn. The entrance board lists when each unit is out of action.",
    "Each {plant} machine will pause briefly during its slot. Check the posted schedule before booking runs.",
    "Scheduled servicing is running at the {plant}. See the notice board for each machine's downtime slot.",
]

GROUP_TYPES = [
    ("choir", "singers", "singer", "conductors", "conductor"),
    ("football club", "players", "player", "coaches", "coach"),
    ("scout troop", "scouts", "scout", "leaders", "leader"),
    ("drama society", "actors", "actor", "directors", "director"),
    ("college", "students", "student", "lecturers", "lecturer"),
    ("swimming club", "swimmers", "swimmer", "coaches", "coach"),
]
TRANSPORT = [("coach", "train"), ("minibus", "train"), ("bus", "ferry"), ("hired van", "rail")]


def estimate_leaf(label, text, keywords, given, ests, expr, cap, sentences):
    """An E4 part: a cost resting on estimates, worked by run_code (not in the
    head) and reported against the request's limit. `given` are the request's
    figures and `ests` the labelled estimates, both (name, value); `expr`
    combines them; `sentences` are the after-tool REPORT's phrasings, formatted
    with total / cap / the estimate names. Returns (Part, total)."""
    env = dict(given + ests)
    total = eval(expr, {"__builtins__": {}}, env)  # digits, names and operators only
    code = SHOW_HELPER + "".join(f"{n} = {v}\n" for n, v in given) \
        + "".join(f"{n} = {v}  # estimated\n" for n, v in ests) + f"show({expr})"
    fmt = dict(env, total=comma(total), cap=comma(cap))
    part = Part(label, text, keywords=keywords, estimate=True, code=code, printed=fnum(total),
                after_tool=sentences.format(**fmt), report=None,
                answer_value=total, answer_kind="value")
    return part, total


def _cap_above(rng, total):
    """A limit the estimated cost stays under: 10-30% headroom, whole thousands."""
    return -(-int(total * rng.choice([1.1, 1.2, 1.3])) // 1000) * 1000


def _requirement_lines(pairs):
    return [f"{label} = {value}." for label, value in pairs]


# ------------------------------------------------------------------- families

def trip_budget(rng, p):
    org, members, member, leaders, leader = pick(rng, GROUP_TYPES)
    lead_n = rng.randint(3, 6)
    per_group = rng.randint(5, 10)
    mem_n = lead_n * per_group
    people = mem_n + lead_n
    days = rng.randint(2, 4)
    flat_t, pp_t = pick(rng, [t for t in TRANSPORT if leader not in t])
    pp = rng.choice([700, 800, 900, 950, 1100, 1200])
    flat = rng.choice([25000, 30000, 36000, 42000, 48000, 55000])
    per_cost = pp * people
    if per_cost == flat:
        flat += 1000
    cheaper, dearer = ((flat_t, flat), (pp_t, per_cost)) if flat < per_cost else ((pp_t, per_cost), (flat_t, flat))
    diff = abs(per_cost - flat)
    cap = rng.choice([10000, 12000, 15000, 18000, 20000])
    est = max(100, (cap // people) // 10 * 10 - 20)
    day_cost = est * people
    assert day_cost < cap, (day_cost, cap)
    budget = rng.choice([120000, 150000, 160000, 200000, 220000])
    intros = [
        "A {org} is taking {m} {members} and {l} {leaders} on a {d}-day trip with a budget of {b} rupees.",
        "A {d}-day trip is planned for a {org}: {m} {members} and {l} {leaders}, with {b} rupees to spend.",
        "Our {org} has {b} rupees for a {d}-day trip with {m} {members} and {l} {leaders}.",
        "For a {d}-day outing, a {org} of {m} {members} and {l} {leaders} has a total budget of {b} rupees.",
        "A {org} with {m} {members} and {l} {leaders} is going away for {d} days on a budget of {b} rupees.",
    ]
    t_txt = f"choose between a {flat_t} that costs {comma(flat)} rupees in total and a {pp_t} at {comma(pp)} rupees per person"
    m_txt = f"plan meals so that each day stays under {comma(cap)} rupees"
    g_txt = f"split the {members} into groups with one {leader} each"
    i_txt = f"decide what to do if a {member} falls ill during the trip"
    request = intros[p % len(intros)].format(org=org, m=mem_n, members=members, l=lead_n,
                                             leaders=leaders, d=days, b=comma(budget))
    request += f" {t_txt[0].upper() + t_txt[1:]}, {m_txt}, {g_txt}, and {i_txt}."
    transport = Part("transport", t_txt[0].upper() + t_txt[1:] + ".", keywords=("transport", flat_t, pp_t),
                     report=(f"Take the {cheaper[0]}: {comma(cheaper[1])} rupees against {comma(dearer[1])} for the "
                             f"{dearer[0]}. The {pp_t} is {comma(pp)} x {people} = {comma(per_cost)} rupees for all "
                             f"{people} travellers, so the {cheaper[0]} saves {comma(diff)} rupees."),
                     wrong=(f"Take the {pp_t if pp * mem_n < flat else flat_t}: the {pp_t} is {comma(pp)} x {mem_n} = "
                            f"{comma(pp * mem_n)} rupees.",
                            f"The output counts only the {mem_n} {members}; the {lead_n} {leaders} travel too, "
                            f"so the {pp_t} is priced for {people} people."),
                     answer_value=[cheaper[1], diff], answer_kind="values")
    meals, _ = estimate_leaf(
        "meals", m_txt[0].upper() + m_txt[1:] + ".", ("meal", "day"),
        [(members.replace(" ", "_"), mem_n), (leaders.replace(" ", "_"), lead_n)],
        [("rupees_per_person_per_day", est)],
        f"({members.replace(' ', '_')} + {leaders.replace(' ', '_')}) * rupees_per_person_per_day", cap,
        pick(rng, ["Meals cost about {total} rupees a day, under the {cap} rupee daily limit, at about "
                   "{rupees_per_person_per_day} rupees per person per day (estimated).",
                   "Meals come to about {total} rupees a day at about {rupees_per_person_per_day} rupees per "
                   "person per day (estimated), under the {cap} rupee limit."]))
    groups = Part("groups", g_txt[0].upper() + g_txt[1:] + ".", keywords=("group",),
                  report=(f"Make {lead_n} groups of {per_group} {members}, one {leader} each: {mem_n} / {lead_n} = "
                          f"{per_group}. Every {member} is in exactly one group."),
                  wrong=(f"Make {per_group} groups of {lead_n} {members}.",
                         f"The output swaps the numbers: {lead_n} {leaders} means {lead_n} groups, of {per_group} each."),
                  answer_value=[per_group], answer_kind="values")
    illness = Part("illness", i_txt[0].upper() + i_txt[1:] + ".", keywords=("ill",),
                   report=pick(rng, ILLNESS).format(leader=leader, member=member))
    reqs = _requirement_lines([("Total budget", f"{comma(budget)} rupees"),
                               (f"{flat_t.capitalize()} cost", f"{comma(flat)} rupees total"),
                               (f"{pp_t.capitalize()} cost", f"{comma(pp)} rupees per person"),
                               ("Daily meal cost", f"under {comma(cap)} rupees"),
                               ("Group leaders", f"one {leader} per group")])
    return Multi("trip_budget", "General Discourse", request, [transport, meals, groups, illness], reqs,
                 figures=dict(people=people, budget=budget))


def event_terminal(rng, p):
    guests = rng.choice([60, 80, 120, 150, 200])
    hall_flat = rng.choice([30000, 40000, 45000, 60000])
    hall_pp = rng.choice([250, 300, 350, 400])
    pp_total = hall_pp * guests
    venue = min(hall_flat, pp_total)
    venue_name = "the flat-fee hall" if hall_flat <= pp_total else "the per-guest hall"
    cater_pp = rng.choice([400, 450, 500, 600])
    cater = cater_pp * guests
    decor = rng.choice([5000, 7500, 10000, 12000])
    total = venue + cater + decor
    budget = total + rng.choice([-8000, 5000, 12000, 20000])
    within = total <= budget
    evt = pick(rng, ["annual dinner", "alumni reunion", "awards night", "charity gala", "team celebration"])
    intros = [
        "We are organising {art} {e} for {g} guests with a budget of {b} rupees.",
        "{Art} {e} for {g} guests must be planned within {b} rupees.",
        "{Art} {e} with {g} guests has a budget of {b} rupees.",
        "Our {e} will host {g} guests and we have {b} rupees.",
        "For {art} {e} of {g} guests, the total budget is {b} rupees.",
    ]
    v_txt = (f"choose between a hall at {comma(hall_flat)} rupees flat and a hall at {hall_pp} rupees per guest")
    c_txt = f"cost the catering at {cater_pp} rupees per guest"
    d_txt = f"include decorations at {comma(decor)} rupees"
    k_txt = "check that the total stays within the budget"
    drinks_each, drink_cost = rng.choice([2, 3]), rng.choice([40, 50, 60, 80])
    drinks_cap = _cap_above(rng, guests * drinks_each * drink_cost)
    w_txt = f"budget welcome drinks separately so they stay under {comma(drinks_cap)} rupees"
    art = "an" if evt[0] in "aeiou" else "a"
    request = intros[p % len(intros)].format(e=evt, g=guests, b=comma(budget), art=art, Art=art.capitalize())
    request += f" {v_txt[0].upper() + v_txt[1:]}, {c_txt}, {d_txt}, {k_txt}, and {w_txt}."
    wp, _ = estimate_leaf(
        "drinks", w_txt[0].upper() + w_txt[1:] + ".", ("drink",),
        [("guests", guests)], [("drinks_per_guest", drinks_each), ("rupees_per_drink", drink_cost)],
        "guests * drinks_per_guest * rupees_per_drink", drinks_cap,
        pick(rng, ["Welcome drinks cost about {total} rupees (estimated), under {cap}. "
                   "That assumes about {drinks_per_guest} drinks per guest and about {rupees_per_drink} rupees each.",
                   "Drinks come to about {total} rupees (estimated), under {cap}. "
                   "That assumes about {rupees_per_drink} rupees a drink and about {drinks_per_guest} per guest."]))
    vp = Part("venue", v_txt[0].upper() + v_txt[1:] + ".", keywords=("hall", "venue"),
              report=(f"Choose {venue_name}: {comma(venue)} rupees. The per-guest hall is "
                      f"{hall_pp} x {guests} = {comma(pp_total)} vs {comma(hall_flat)} flat."),
              answer_value=[venue], answer_kind="values")
    cp = Part("catering", c_txt[0].upper() + c_txt[1:] + ".", keywords=("catering",),
              report=f"Catering costs {comma(cater)} rupees. ({cater_pp} x {guests} = {comma(cater)}.)",
              answer_value=[cater], answer_kind="values")
    dp = Part("decor", d_txt[0].upper() + d_txt[1:] + ".", keywords=("decoration",),
              report=f"Decorations cost {comma(decor)} rupees.",
              answer_value=[decor], answer_kind="values")
    verdict = (f"under {comma(budget)} by {comma(budget - total)}" if within
               else f"over {comma(budget)} by {comma(total - budget)}")
    kp = Part("check", k_txt[0].upper() + k_txt[1:] + ".", deps=["venue", "catering", "decor"],
              keywords=("budget", "total"),
              report=(f"Total is {comma(total)} rupees, {verdict} rupees. "
                      f"{comma(venue)} + {comma(cater)} = {comma(venue + cater)}, and "
                      f"{comma(venue + cater)} + {comma(decor)} = {comma(total)}."),
              answer_value=[total, abs(budget - total)], answer_kind="values")
    reqs = _requirement_lines([("Total budget", f"{comma(budget)} rupees"), ("Guests", str(guests)),
                               ("Catering", f"{cater_pp} rupees per guest"), ("Decorations", f"{comma(decor)} rupees"),
                               ("Welcome drinks", f"under {comma(drinks_cap)} rupees")])
    return Multi("event_terminal", "Finance & Quantitative Analysis", request, [vp, cp, dp, kp, wp], reqs,
                 figures=dict(total=total))


def staged_circuit(rng, p):
    v = 230
    r = rng.choice([23, 46, 115, 230])
    i = v // r
    pw = v * i
    hours = rng.choice([2, 3, 4, 6, 8])
    rate = rng.choice([6, 7, 8, 9])
    cost = pw * hours / 1000 * rate
    dev = pick(rng, ["heater", "kiln", "water boiler", "oven", "dryer"])
    intros = [
        "A {dev} has a resistance of {r} ohms and runs from a {v} V supply for {h} hours a day; electricity costs {c} rupees per kWh.",
        "Our {dev} ({r} ohms) is connected to {v} volts and used {h} hours daily, with power priced at {c} rupees per kWh.",
        "A {r}-ohm {dev} operates on {v} V for {h} hours each day at an electricity price of {c} rupees per kWh.",
        "Consider a {dev} of {r} ohms on a {v} V mains supply, used for {h} hours a day, electricity {c} rupees per kWh.",
        "A {dev} with {r} ohms resistance runs {h} hours a day from {v} V; each kWh costs {c} rupees.",
    ]
    request = intros[p % len(intros)].format(dev=dev, r=r, v=v, h=hours, c=rate)
    request += " Find the current it draws, then its power, then its daily electricity cost."
    cur = Part("current", f"Find the current the {r}-ohm {dev} draws on {v} V.", keywords=("current",),
               report=f"The current is {v} / {r} = {i} A.",
               answer_value=[i], answer_kind="values")
    power = Part("power", f"Find the power of the {dev} at {v} V.", deps=["current"], keywords=("power",),
                 report=f"Using the {i} A current, the power is {v} x {i} = {comma(pw)} W.",
                 answer_value=[pw], answer_kind="values")
    code = SHOW_HELPER + f"power_w = {pw}\nhours = {hours}\nrate = {rate}\nshow(round(power_w * hours / 1000 * rate, 8))"
    printed = fnum(cost)
    costp = Part("cost", f"Find the daily electricity cost of the {dev} for {hours} hours at {rate} rupees per kWh.",
                 deps=["power"], keywords=("cost", "electricity"), code=code, printed=printed,
                 after_tool=(f"The daily cost is {printed} rupees: {comma(pw)} W for {hours} hours at {rate} rupees "
                             f"per kWh."),
                 report=None)
    reqs = _requirement_lines([("Supply voltage", f"{v} V"), ("Resistance", f"{r} ohms"),
                               ("Daily use", f"{hours} hours"), ("Electricity price", f"{rate} rupees per kWh")])
    return Multi("staged_circuit", "Electrical & Computer Engineering", request, [cur, power, costp], reqs,
                 figures=dict(i=i, pw=pw))


def office_move(rng, p):
    n = rng.choice([18, 24, 30, 36, 42, 50])
    k = rng.choice([4, 6, 8])
    tables = -(-n // k)
    team = pick(rng, ["design team", "finance team", "support team", "research group", "sales team"])
    intros = [
        "Our {t} of {n} people is moving to a new office.",
        "A {t} with {n} staff is relocating to new premises.",
        "We are moving the {n}-person {t} to a new office.",
        "The {t} ({n} people) moves to a new office next month.",
        "A new office is ready for our {t} of {n} people.",
    ]
    crates_each, crate_cost = rng.choice([2, 3]), rng.choice([80, 100, 120, 150])
    crate_cap = _cap_above(rng, n * crates_each * crate_cost)
    p_txt = "pack and label the equipment"
    s_txt = f"set up the new office by drawing a seating plan for {n} people at tables of {k} and preparing a network checklist"
    b_txt = f"budget packing crates so they stay under {comma(crate_cap)} rupees"
    c_txt = "send clients the new address"
    request = intros[p % len(intros)].format(t=team, n=n) + f" Please {p_txt}, {s_txt}, {b_txt}, and {c_txt}."
    crates, _ = estimate_leaf(
        "crates", b_txt[0].upper() + b_txt[1:] + ".", ("crate",),
        [("people", n)], [("crates_per_person", crates_each), ("rupees_per_crate", crate_cost)],
        "people * crates_per_person * rupees_per_crate", crate_cap,
        pick(rng, ["Crates cost about {total} rupees, under the {cap} limit, at about {crates_per_person} crates "
                   "per person and {rupees_per_crate} rupees a crate (estimated).",
                   "Packing crates come to about {total} rupees at about {rupees_per_crate} rupees a crate and "
                   "{crates_per_person} crates per person (estimated), under the {cap} limit."]))
    seat = Part("seating", f"Draw a seating plan for {n} people at tables of {k}.", keywords=("seat", "table"),
                report=(f"Use {tables} tables of {k}: {n} / {k} rounds up to {tables}. "
                        f"Seat each team together and leave the spare seats at the last table."
                        if n % k else
                        f"Use {tables} tables of {k}: {n} / {k} = {tables}. Seat each team together; "
                        f"every table is full."),
                answer_value=[tables], answer_kind="values")
    net = Part("network", "Prepare a network checklist for the new office.", keywords=("network",),
               report=pick(rng, NETWORK).format(team=team))
    setup = Part("setup", s_txt[0].upper() + s_txt[1:] + ".", role="decomposer", pieces=[seat, net],
                 keywords=("office", "seat", "network"))
    pack = Part("packing", "Pack and label the equipment.", keywords=("pack", "label"),
                report=pick(rng, PACKING).format(team=team))
    notify = Part("clients", "Send clients the new address.", keywords=("client", "address"),
                  report=pick(rng, NOTIFY).format(team=team))
    reqs = _requirement_lines([("Team size", f"{n} people"), ("Table size", f"{k} people per table"),
                               ("Crates", f"under {comma(crate_cap)} rupees")])
    return Multi("office_move", "Professional Communications", request, [pack, setup, crates, notify], reqs,
                 figures=dict(n=n, k=k))


def product_launch(rng, p):
    cost = rng.choice([400, 600, 800, 1200, 1500])
    margin = rng.choice([20, 25, 30, 40, 50])
    price = cost * (100 + margin) // 100
    guests = rng.choice([50, 80, 100, 120])
    flat = rng.choice([20000, 25000, 30000])
    per = rng.choice([200, 250, 300])
    per_total = per * guests
    venue_cost = min(flat, per_total)
    which = "the flat-fee venue" if flat <= per_total else "the per-guest venue"
    staff = rng.choice([12, 16, 20, 24, 30])
    gsize = rng.choice([4, 5, 6])
    groups = -(-staff // gsize)
    prod = pick(rng, ["water filter", "desk lamp", "bike lock", "travel mug", "garden sensor"])
    intros = [
        "We are launching a new {p}.",
        "Our company is bringing a new {p} to market.",
        "A new {p} goes on sale next quarter.",
        "The launch of our new {p} is being planned.",
        "The team is preparing to launch a {p}.",
    ]
    pr_txt = f"set the price at the unit cost of {comma(cost)} rupees plus a {margin}% margin"
    ev_txt = (f"run the launch event by booking a venue for {guests} guests (a venue at {comma(flat)} rupees flat or one "
              f"at {per} rupees per guest) and preparing the materials, a press note and a flyer")
    tr_txt = f"train the {staff}-person sales team in groups of {gsize}"
    request = intros[p % len(intros)].format(p=prod) + f" Please {pr_txt}, {ev_txt}, and {tr_txt}."
    price_p = Part("price", pr_txt[0].upper() + pr_txt[1:] + ".", keywords=("price", "margin"),
                   code=SHOW_HELPER + f"cost = {cost}\nmargin = {margin}\nshow(round(cost * (100 + margin) / 100, 8))",
                   printed=fnum(price),
                   after_tool=(f"The price is {fnum(price)} rupees: the unit cost of {comma(cost)} rupees with "
                               f"a {margin}% margin."))
    venue = Part("venue", f"Book a venue for {guests} guests: one at {comma(flat)} rupees flat or one at {per} rupees per guest.",
                 keywords=("venue",),
                 report=(f"Book {which}: {comma(venue_cost)} rupees, since {per} x {guests} = {comma(per_total)} "
                         f"against {comma(flat)} flat."),
                 answer_value=[venue_cost], answer_kind="values")
    press_tasks = [
        f"Write the press note for the {prod}.",
        f"Draft a launch press note announcing the {prod}.",
        f"Prepare the media press note covering the {prod}.",
        f"Produce a concise press note for our {prod}.",
        f"Compose the {prod} launch press note.",
    ]
    flyer_tasks = [
        f"Design the flyer for the {prod}.",
        f"Lay out a launch flyer featuring the {prod}.",
        f"Create a one-page flyer for our {prod}.",
        f"Prepare the event flyer showcasing the {prod}.",
        f"Make a product flyer for the {prod}.",
    ]
    press = Part("press", press_tasks[p % len(press_tasks)], keywords=("press",),
                 report=pick(rng, PRESS).format(prod=prod))
    flyer = Part("flyer", flyer_tasks[p % len(flyer_tasks)], keywords=("flyer",),
                 report=pick(rng, FLYER).format(prod=prod))
    materials = Part("materials", f"Prepare the {prod} launch materials: a press note and a flyer.",
                     role="decomposer", pieces=[press, flyer], keywords=("material", "press", "flyer"))
    event = Part("event", ev_txt[0].upper() + ev_txt[1:] + ".", role="decomposer", pieces=[venue, materials],
                 keywords=("event", "venue"))
    train = Part("training", tr_txt[0].upper() + tr_txt[1:] + ".", keywords=("train", "sales"),
                 report=(f"Run {groups} training groups: {staff} / {gsize} "
                         + (f"rounds up to {groups}. " if staff % gsize else f"= {groups}. ") +
                         f"Each group gets the same session on the product and its price."),
                 answer_value=[groups], answer_kind="values")
    reqs = _requirement_lines([("Unit cost", f"{comma(cost)} rupees"), ("Margin", f"{margin}%"),
                               ("Guests", str(guests)), ("Sales team", f"{staff} people in groups of {gsize}")])
    return Multi("product_launch", "Professional Communications", request, [price_p, event, train], reqs,
                 figures=dict(price=price))


def data_migration(rng, p):
    records = rng.choice([7200000, 10800000, 14400000, 21600000])
    rate = rng.choice([500, 1000, 2000])
    hours = float(fnum(records / rate / 3600))
    secs = records // rate
    need = hours + 1
    w1, w2 = rng.choice([4, 6, 8]), rng.choice([10, 12, 14])
    choice = "the Saturday window" if need <= w1 else ("the Sunday window" if need <= w2 else None)
    intros = [
        "We must migrate a database of {N} records, copied at {r} records per second.",
        "A {N}-record database is being moved to a new server at a copy rate of {r} records per second.",
        "Our database holds {N} records and the copy tool moves {r} records per second.",
        "The migration covers {N} records; the copy runs at {r} records per second.",
        "The migration copies {N} records at a steady {r} records per second.",
    ]
    e_txt = "estimate the copy time in hours"
    c_txt = (f"choose the shorter cutover window (Saturday, {w1} hours, or Sunday, {w2} hours) that fits the "
             f"copy time plus a 1-hour check")
    r_txt = "write a rollback plan"
    request = intros[p % len(intros)].format(N=comma(records), r=comma(rate)) + f" Please {e_txt}, {c_txt}, and {r_txt}."
    est = Part("estimate", f"Estimate the copy time in hours for {comma(records)} records at {comma(rate)} records per second.",
               keywords=("copy", "time"),
               code=SHOW_HELPER + f"records = {records}\nrate = {rate}\nshow(round(records / rate / 3600, 8))",
               printed=fnum(records / rate / 3600),
               after_tool=(f"The copy takes {fnum(records / rate / 3600)} hours for {comma(records)} records at "
                           f"{comma(rate)} records per second."))
    pick_txt = (f"Use {choice}: the {fnum(hours)}-hour copy plus the 1-hour check needs {fnum(need)} hours."
                if choice else
                f"Neither window fits (Sunday is {w2} hours): the {fnum(hours)}-hour copy plus the 1-hour check needs {fnum(need)} hours.")
    win = Part("window", c_txt[0].upper() + c_txt[1:] + ".", deps=["estimate"], keywords=("window", "cutover"),
               report=pick_txt, answer_value=[need], answer_kind="values")
    srv = pick(rng, ["database", "primary node", "source server", "legacy cluster", "archive host"])
    rb = Part("rollback", f"Write a rollback plan for the {srv}.", keywords=("rollback",),
              report=pick(rng, ROLLBACK).format(srv=srv))
    reqs = _requirement_lines([("Records", comma(records)), ("Copy rate", f"{comma(rate)} records per second"),
                               ("Saturday window", f"{w1} hours"), ("Sunday window", f"{w2} hours")])
    return Multi("data_migration", "Data Engineering", request, [est, win, rb], reqs, figures=dict(hours=hours))


def lab_study(rng, p):
    groups = rng.choice([2, 3, 4])
    per = rng.choice([10, 12, 15, 20])
    people = groups * per
    samples = rng.choice([2, 3, 4])
    price = rng.choice([150, 200, 250, 400])
    total_samples = people * samples
    cost = total_samples * price
    per_day = rng.choice([20, 30, 40, 60])
    days = -(-total_samples // per_day)
    intros = [
        "A lab study enrols {n} participants split equally into {g} groups.",
        "Our study has {n} participants in {g} equal groups.",
        "A trial of {n} participants is divided evenly into {g} groups.",
        "We are running a study with {n} participants across {g} equal groups.",
        "{n} participants join a lab study in {g} groups of equal size.",
    ]
    request = intros[p % len(intros)].format(n=people, g=groups)
    request += (f" Each participant gives {samples} samples, each sample costs {price} rupees to process, and the lab "
                f"processes {per_day} samples a day. Find the group size, the total processing cost, and the number of "
                f"days processing takes.")
    gp = Part("size", f"Find the group size for {people} participants in {groups} groups.", keywords=("group",),
              report=f"Each group has {people} / {groups} = {per} participants.",
              answer_value=[per], answer_kind="values")
    cp = Part("cost", f"Find the total processing cost at {samples} samples per participant and {price} rupees per sample.",
              keywords=("cost",),
              report=(f"Processing costs {comma(cost)} rupees: {people} x {samples} = {total_samples} samples at "
                      f"{price} rupees each."),
              answer_value=[cost], answer_kind="values")
    dp = Part("days", f"Find the number of days processing takes at {per_day} samples a day.", keywords=("day",),
              report=(f"Processing takes {days} day{'s' if days != 1 else ''}: {total_samples} samples at "
                      f"{per_day} a day" + (", rounded up to whole days." if total_samples % per_day else ".")),
              answer_value=[days], answer_kind="values")
    reqs = _requirement_lines([("Participants", str(people)), ("Groups", str(groups)),
                               ("Samples per participant", str(samples)), ("Lab capacity", f"{per_day} samples per day")])
    return Multi("lab_study", "Biomedical & Life Sciences", request, [gp, cp, dp], reqs, figures=dict(cost=cost))


def garden_plan(rng, p):
    plot = rng.choice([10, 12, 15, 20])
    plots = rng.choice([12, 18, 24, 30])
    area = plot * plots
    fam = rng.choice([3, 4, 6])
    while plots % fam:
        fam -= 1
    each = plots // fam
    water = rng.choice([50, 80, 100, 120])
    monthly = plots * water
    intros = [
        "A community garden of {a} square metres is divided into plots of {p} square metres.",
        "We have {a} square metres of garden to split into {p}-square-metre plots.",
        "A {a} square metre garden will be laid out in plots of {p} square metres each.",
        "Our shared garden covers {a} square metres, cut into plots of {p} square metres.",
        "The garden is {a} square metres and each plot is {p} square metres.",
    ]
    request = intros[p % len(intros)].format(a=area, p=plot)
    request += (f" {fam} families share the plots equally and water costs {water} rupees per plot per month. "
                f"Find the number of plots, how many plots each family gets, the monthly water cost, and set a "
                f"watering rota.")
    np_ = Part("plots", f"Find the number of {plot}-square-metre plots in the {area} square metre garden.",
               keywords=("plot",),
               report=f"There are {area} / {plot} = {plots} plots.",
               answer_value=[plots], answer_kind="values")
    ep = Part("share", f"Find how many plots each of the {fam} families gets.", deps=["plots"],
              keywords=("family", "plot"),
              report=f"Using the {plots} plots, each family gets {plots} / {fam} = {each} plots.",
              answer_value=[each], answer_kind="values")
    wp = Part("water", f"Find the monthly water cost at {water} rupees per plot.", deps=["plots"], keywords=("water",),
              report=f"Water costs {plots} x {water} = {comma(monthly)} rupees a month.",
              answer_value=[monthly], answer_kind="values")
    rp = Part("rota", f"Set a watering rota for the {fam} families.", keywords=("rota", "water"), report=pick(rng, ROTA))
    reqs = _requirement_lines([("Garden area", f"{area} square metres"), ("Plot size", f"{plot} square metres"),
                               ("Families", str(fam)), ("Water", f"{water} rupees per plot per month")])
    return Multi("garden_plan", "General Discourse", request, [np_, ep, wp, rp], reqs, figures=dict(plots=plots))


COFFEE_EST = [100, 120, 150]


def conference_logistics(rng, p):
    attendees = rng.choice([120, 150, 180, 240, 300])
    speakers = rng.choice([6, 8, 10, 12])
    rooms = rng.choice([3, 4, 5, 6])
    while attendees % rooms:
        rooms -= 1
    per_room = attendees // rooms
    badges = attendees + speakers
    days = rng.choice([1, 2, 3])
    cup = rng.choice(COFFEE_EST)
    coffee_cap = rng.choice([30000, 40000, 50000, 60000])
    est_cups = 2
    coffee_day = cup * est_cups * badges
    while coffee_day >= coffee_cap:
        cup -= 10
        coffee_day = cup * est_cups * badges
    name = pick(rng, ["data summit", "design forum", "health workshop", "teachers' conference", "robotics meetup"])
    intros = [
        "A {d}-day {n} expects {a} attendees and {s} speakers, with sessions split across {r} rooms.",
        "Our {n} runs for {d} days with {a} attendees, {s} speakers and {r} session rooms.",
        "The {n} ({d} days) will host {a} attendees and {s} speakers in {r} rooms.",
        "For the {d}-day {n} there are {a} attendees, {s} speakers and {r} rooms.",
        "{a} attendees and {s} speakers are coming to a {d}-day {n} that uses {r} rooms.",
    ]
    request = intros[p % len(intros)].format(d=days, n=name, a=attendees, s=speakers, r=rooms)
    request += (f" Please count the name badges needed for everyone, split the attendees equally across the rooms, "
                f"budget coffee so each day stays under {comma(coffee_cap)} rupees, and write the welcome message.")
    bp = Part("badges", f"Count the name badges needed for {attendees} attendees and {speakers} speakers.",
              keywords=("badge",),
              report=f"Print {badges} badges: {attendees} attendees + {speakers} speakers = {badges}.",
              answer_value=[badges], answer_kind="values")
    rp = Part("rooms", f"Split the {attendees} attendees equally across the {rooms} rooms.", keywords=("room",),
              report=f"Put {per_room} attendees in each room: {attendees} / {rooms} = {per_room}.",
              answer_value=[per_room], answer_kind="values")
    cp, _ = estimate_leaf(
        "coffee", f"Budget coffee so each day stays under {comma(coffee_cap)} rupees.", ("coffee",),
        [("attendees", attendees), ("speakers", speakers)], [("cups_each", est_cups), ("rupees_per_cup", cup)],
        "(attendees + speakers) * cups_each * rupees_per_cup", coffee_cap,
        pick(rng, ["Coffee costs about {total} rupees a day, under the {cap} limit. That assumes about "
                   "{rupees_per_cup} rupees a cup and {cups_each} cups each (estimated).",
                   "Coffee comes to about {total} rupees a day at about {rupees_per_cup} rupees a cup and "
                   "{cups_each} cups each (estimated), under the {cap} limit."]))
    wp = Part("welcome", f"Write the welcome message for the {name}.", keywords=("welcome",),
              report=pick(rng, WELCOME).format(name=name))
    reqs = _requirement_lines([("Attendees", str(attendees)), ("Speakers", str(speakers)),
                               ("Rooms", str(rooms)), ("Daily coffee cost", f"under {comma(coffee_cap)} rupees")])
    return Multi("conference_logistics", "Professional Communications", request, [bp, rp, cp, wp], reqs,
                 figures=dict(badges=badges))


def maintenance_plan(rng, p):
    machines = rng.choice([12, 16, 20, 24, 30])
    techs = rng.choice([2, 3, 4])
    while machines % techs:
        techs -= 1
    each = machines // techs
    part_cost = rng.choice([1500, 2200, 3000, 4500])
    parts_total = machines * part_cost
    plant = pick(rng, ["bottling plant", "print shop", "textile mill", "packing line", "workshop"])
    intros = [
        "Our {pl} has {m} machines due for service and {t} technicians.",
        "A {pl} must service {m} machines this month with {t} technicians.",
        "{m} machines in the {pl} need their quarterly service; {t} technicians are available.",
        "The {pl} has {t} technicians to service its {m} machines.",
        "Service is due on {m} machines at the {pl}, shared by {t} technicians.",
    ]
    litres_each, litre_cost = rng.choice([2, 3, 4]), rng.choice([250, 300, 400])
    supply_cap = _cap_above(rng, machines * litres_each * litre_cost)
    request = intros[p % len(intros)].format(pl=plant, m=machines, t=techs)
    request += (f" Each machine needs one spare part at {comma(part_cost)} rupees. Please split the machines equally "
                f"among the technicians, cost the spare parts, budget cleaning fluid so it stays under "
                f"{comma(supply_cap)} rupees, and write the downtime notice for staff.")
    fluid, _ = estimate_leaf(
        "fluid", f"Budget cleaning fluid so it stays under {comma(supply_cap)} rupees.", ("fluid", "cleaning"),
        [("machines", machines)], [("litres_per_machine", litres_each), ("rupees_per_litre", litre_cost)],
        "machines * litres_per_machine * rupees_per_litre", supply_cap,
        pick(rng, ["Cleaning fluid costs about {total} rupees, under the {cap} limit, at about {litres_per_machine} "
                   "litres per machine and {rupees_per_litre} rupees a litre (estimated).",
                   "Cleaning fluid comes to about {total} rupees at about {rupees_per_litre} rupees a litre and "
                   "{litres_per_machine} litres per machine (estimated), under the {cap} limit."]))
    sp = Part("split", f"Split the {machines} machines equally among the {techs} technicians.", keywords=("technician",),
              report=f"Give each technician {each} machines: {machines} / {techs} = {each}.",
              answer_value=[each], answer_kind="values")
    cp = Part("parts", f"Cost the {machines} spare parts at {comma(part_cost)} rupees each.", keywords=("part",),
              report=f"Spare parts cost {machines} x {comma(part_cost)} = {comma(parts_total)} rupees.",
              answer_value=[parts_total], answer_kind="values")
    dp = Part("notice", f"Write the downtime notice for {plant} staff.", keywords=("notice", "downtime"),
              report=pick(rng, DOWNTIME).format(plant=plant))
    reqs = _requirement_lines([("Machines", str(machines)), ("Technicians", str(techs)),
                               ("Spare part", f"{comma(part_cost)} rupees per machine"),
                               ("Cleaning fluid", f"under {comma(supply_cap)} rupees")])
    return Multi("maintenance_plan", "Mechanical Engineering", request, [sp, cp, fluid, dp], reqs,
                 figures=dict(parts_total=parts_total))


STALL_NOTES = [
    "Give every vendor a numbered pitch, a contact name and an arrival time, and send the list a week ahead.",
    "List each vendor with their pitch number, what they sell and their set-up time.",
    "Make a vendor sheet with names, pitch numbers and phone numbers, and share it with the gate team.",
    "Record each vendor's pitch, goods and arrival slot, and post the list at the entrance.",
    "Assign pitch numbers to vendors, note their goods, and confirm each one by phone.",
    "Keep a vendor list with pitch, goods and contact, and send it to every stallholder.",
]
SAFETY = [
    "Mark first-aid points at both ends of the ground, keep the exits clear, and brief volunteers on whom to call.",
    "Set up a first-aid tent near the entrance, keep walkways and exits open, and give stewards a radio each.",
    "Place first aid by the main path, mark the exits, and run a short briefing for volunteers before opening.",
    "Keep two clear exits, put a first-aid table at the gate, and make sure every steward knows the emergency number.",
    "Assign a first-aider, mark exits and keep them open, and tell volunteers where to send anyone who needs help.",
    "Plan first-aid cover, clear exit routes and a steward briefing on lost children and emergencies.",
]


def festival_plan(rng, p):
    stalls = rng.choice([24, 30, 36, 40, 48])
    rows = rng.choice([3, 4, 6])
    while stalls % rows:
        rows -= 1
    per_row = stalls // rows
    fee = rng.choice([500, 750, 1000, 1200])
    income = stalls * fee
    name = pick(rng, ["spring fair", "food festival", "craft market", "harvest fete", "book fair"])
    intros = [
        "Our {n} will have {s} stalls laid out in {r} rows.",
        "The {n} plans {s} stalls arranged in {r} rows.",
        "{s} stalls in {r} rows are planned for the {n}.",
        "A {n} is being organised with {s} stalls set out in {r} rows.",
        "The {n} has room for {s} stalls in {r} rows.",
    ]
    request = intros[p % len(intros)].format(n=name, s=stalls, r=rows)
    request += (f" Each stall pays {fee} rupees. Please organise the stalls by planning the layout of the rows and "
                f"preparing the vendor list, plan the safety cover, and work out the stall income.")
    layout = Part("layout", f"Plan the layout of {stalls} stalls in {rows} rows.", keywords=("stall", "row"),
                  report=f"Put {per_row} stalls in each row: {stalls} / {rows} = {per_row}.",
                  answer_value=[per_row], answer_kind="values")
    vendors = Part("vendors", "Prepare the vendor list.", keywords=("vendor",), report=pick(rng, STALL_NOTES))
    org = Part("stalls", "Organise the stalls by planning the layout of the rows and preparing the vendor list.",
               role="decomposer", pieces=[layout, vendors], keywords=("stall", "vendor", "row"))
    safety = Part("safety", "Plan the safety cover.", keywords=("safety",), report=pick(rng, SAFETY))
    money = Part("income", "Work out the stall income.", keywords=("income", "pay"),
                 report=f"Stall income is {stalls} x {fee} = {comma(income)} rupees.",
                 answer_value=[income], answer_kind="values")
    reqs = _requirement_lines([("Stalls", str(stalls)), ("Rows", str(rows)), ("Stall fee", f"{fee} rupees")])
    return Multi("festival_plan", "General Discourse", request, [org, safety, money], reqs,
                 figures=dict(income=income))


SIGN_NOTES = [
    "Order an illuminated {branch} fascia sign and vinyl window hours with the street number clearly legible.",
    "Install the {branch} entrance signboard above the door and display weekday opening hours beside it.",
    "Mount the main {branch} street sign at eye level and print directional signs for the service counter.",
    "Put up the {branch} exterior fascia board and place clear queue signs near the reception desk.",
    "Prepare a weatherproof {branch} shopfront sign and matching window lettering for business hours.",
]
BROCHURE_NOTES = [
    "Print a tri-fold {branch} leaflet listing hours, core services, phone number and the branch address.",
    "Prepare a two-page {branch} handout covering opening times, contact details and how to book an appointment.",
    "Lay out a concise {branch} welcome card with address, opening hours and customer support contacts.",
    "Write a single-sheet {branch} brochure stating services offered, opening times and helpdesk contact.",
    "Produce a counter {branch} flyer summarising opening hours, services and telephone support.",
]
DESK_NOTES = [
    "Brief {branch} opening-day staff on visitor check-in, emergency exits and handover procedures before doors open.",
    "Assign {branch} counter volunteers, test point-of-sale terminals and post the supervisor escalation number.",
    "Run a {branch} pre-opening walkthrough covering reception duties, fire exits and daily cash-up rules.",
    "Prepare a {branch} opening checklist for reception staff: keys, terminal checks and customer sign-in.",
    "Hold a short {branch} team briefing on reception greeting, queue management and end-of-day lock-up.",
]


def branch_opening(rng, p):
    """3-level train family (D11): gives N2 a second train family alongside product_launch."""
    staff = rng.choice([12, 16, 20, 24, 30])
    shifts = rng.choice([2, 3, 4])
    while staff % shifts:
        shifts -= 1
    per_shift = staff // shifts
    desks = rng.choice([4, 6, 8, 10])
    monitor_cost = rng.choice([8000, 10000, 12000, 15000])
    equip_total = desks * monitor_cost
    cap_per_shift = rng.choice([10000, 15000, 20000])
    est_uniform = rng.choice([800, 1000, 1200])
    while est_uniform * staff >= cap_per_shift * shifts:
        est_uniform -= 100
    branch = pick(rng, ["city branch", "north clinic", "harbour depot", "park showroom", "station kiosk"])
    intros = [
        "We are opening a new {b} with {s} staff working across {sh} equal shifts.",
        "Our {b} opens next month with {s} staff split evenly into {sh} shifts.",
        "A new {b} requires {s} staff organised into {sh} shifts of equal size.",
        "The {b} launch covers {s} staff over {sh} equal shifts.",
        "{s} staff in {sh} equal shifts will run the new {b}.",
    ]
    eq_txt = f"cost the {desks} desk terminals at {comma(monitor_cost)} rupees each"
    sh_txt = f"assign {staff} staff across {shifts} shifts"
    sg_txt = "prepare the branch materials: an entrance sign note and a customer brochure"
    ops_txt = (f"run opening operations by assigning the {staff} staff across {shifts} shifts and preparing the "
               f"branch materials, an entrance sign note and a customer brochure")
    br_txt = "write the opening-day desk briefing"
    request = intros[p % len(intros)].format(b=branch, s=staff, sh=shifts)
    request += f" There are {desks} desk terminals costing {comma(monitor_cost)} rupees each. Please {eq_txt}, {ops_txt}, and {br_txt}."
    equip = Part("equipment", eq_txt[0].upper() + eq_txt[1:] + ".",
                 code=SHOW_HELPER + f"desks = {desks}\ncost = {monitor_cost}\nshow(desks * cost)",
                 printed=fnum(equip_total),
                 after_tool=f"Total cost for the {desks} desk terminals at {comma(monitor_cost)} rupees each is {comma(equip_total)} rupees.",
                 keywords=("terminal", "desk", "cost"), answer_value=equip_total, answer_kind="value")
    roster = Part("roster", f"Assign {staff} staff equally across {shifts} shifts.", keywords=("staff", "shift"),
                  report=f"Assign {per_shift} staff per shift: {staff} / {shifts} = {per_shift}.",
                  answer_value=[per_shift], answer_kind="values")
    sign_tasks = [
        f"Write the entrance sign note for the {branch}.",
        f"Specify the storefront sign plan for our {branch}.",
        f"Prepare the {branch} entrance sign brief.",
        f"Outline the shopfront sign note for the {branch}.",
        f"Draft the {branch} entrance signage instructions.",
    ]
    brochure_tasks = [
        f"Write the customer brochure note for the {branch}.",
        f"Draft a visitor brochure plan for our {branch}.",
        f"Prepare the {branch} customer brochure brief.",
        f"Outline the service brochure for the {branch}.",
        f"Produce the {branch} customer leaflet note.",
    ]
    sign = Part("sign", sign_tasks[p % len(sign_tasks)], keywords=("sign",),
                report=pick(rng, SIGN_NOTES).format(branch=branch))
    brochure = Part("brochure", brochure_tasks[p % len(brochure_tasks)], keywords=("brochure",),
                    report=pick(rng, BROCHURE_NOTES).format(branch=branch))
    materials = Part("materials", f"Prepare the {branch} materials: an entrance sign note and a customer brochure.",
                     role="decomposer", pieces=[sign, brochure], keywords=("sign", "brochure", "material"))
    ops = Part("operations", ops_txt[0].upper() + ops_txt[1:] + ".", role="decomposer",
               pieces=[roster, materials], keywords=("shift", "material", "staff"))
    brief = Part("briefing", br_txt[0].upper() + br_txt[1:] + ".", keywords=("briefing", "desk"),
                 report=pick(rng, DESK_NOTES).format(branch=branch))
    reqs = _requirement_lines([("Staff", str(staff)), ("Shifts", str(shifts)),
                               ("Desk terminals", f"{desks} at {comma(monitor_cost)} rupees each")])
    return Multi("branch_opening", "Professional Communications", request, [equip, ops, brief], reqs,
                 figures=dict(equip_total=equip_total))


BANNER_NOTES = [
    "Print a backdrop {expo} banner with the theme title, dates and main sponsor logos near the base.",
    "Hang an overhead {expo} entrance banner displaying event title, dates and directional hall arrows.",
    "Mount a wide {expo} foyer banner stating dates, floor numbers and registration desk location.",
    "Prepare a fabric {expo} stage banner showing the programme name, dates and partner credits.",
    "Order two standing {expo} banners with opening hours, hall map key and sponsor line.",
]
PROG_NOTES = [
    "Compile a pocket {expo} programme listing session times, room numbers and keynote titles.",
    "Produce a folded {expo} schedule with track times, hall map and speaker index.",
    "Print a one-sheet {expo} timetable grouping morning and afternoon sessions by room.",
    "Lay out a concise {expo} guide with talk times, room codes and registration desk hours.",
    "Create a visitor {expo} programme sheet showing session blocks, room numbers and break times.",
]
STAGE_NOTES = [
    "Confirm {expo} microphone checks, stage lighting cues and speaker arrival times shortly before doors open.",
    "Assign a {expo} stage steward, test projection cables and distribute printed cue sheets to moderators.",
    "Run a morning {expo} AV check covering lapel mics, slide clickers and emergency announcements.",
    "Verify {expo} podium timers, backup laptops and stage entry cues with the technical crew.",
    "Test {expo} hall acoustics, stage seating layout and moderator handover prompts ahead of opening.",
]


def expo_plan(rng, p):
    """3-level held-out family (D11): provides N2 rows in locked.jsonl."""
    booths = rng.choice([20, 24, 30, 36, 40])
    aisles = rng.choice([2, 3, 4, 5])
    while booths % aisles:
        aisles -= 1
    per_aisle = booths // aisles
    chairs = rng.choice([80, 100, 120, 150])
    rent = rng.choice([120, 150, 200, 250])
    chair_cost = chairs * rent
    expo = pick(rng, ["tech expo", "science fair", "makers showcase", "career forum", "green summit"])
    intros = [
        "Our {ex} has {b} exhibitor booths arranged in {a} equal aisles and needs {ch} chairs rented at {r} rupees each.",
        "A {ex} is planning {b} booths across {a} equal aisles, plus {ch} hired chairs at {r} rupees apiece.",
        "For the {ex}, {b} booths sit in {a} equal aisles and {ch} chairs are hired at {r} rupees per chair.",
        "The {ex} sets up {b} booths in {a} aisles of equal length and rents {ch} chairs at {r} rupees each.",
        "Planning the {ex}: {b} booths across {a} equal aisles, with {ch} rental chairs at {r} rupees each.",
    ]
    ch_txt = f"cost the {ch} hired chairs at {r} rupees each" if False else f"cost the {chairs} hired chairs at {rent} rupees each"
    hall_txt = (f"organise the hall by planning the {booths} booths across {aisles} aisles and preparing the print "
                f"collateral, a hall banner and a printed programme")
    av_txt = "prepare the stage AV briefing"
    request = intros[p % len(intros)].format(ex=expo, b=booths, a=aisles, ch=chairs, r=rent)
    request += f" Please {ch_txt}, {hall_txt}, and {av_txt}."
    chair_p = Part("chairs", ch_txt[0].upper() + ch_txt[1:] + ".",
                   code=SHOW_HELPER + f"chairs = {chairs}\nrent = {rent}\nshow(chairs * rent)",
                   printed=fnum(chair_cost),
                   after_tool=f"Total cost for the {chairs} chairs at {rent} rupees each is {comma(chair_cost)} rupees.",
                   keywords=("chair", "cost"), answer_value=chair_cost, answer_kind="value")
    aisle_p = Part("aisles", f"Arrange the {booths} booths equally across {aisles} aisles.", keywords=("booth", "aisle"),
                   report=f"Place {per_aisle} booths per aisle: {booths} / {aisles} = {per_aisle}.",
                   answer_value=[per_aisle], answer_kind="values")
    banner_tasks = [
        f"Write the hall banner brief for the {expo}.",
        f"Prepare the entrance banner note for our {expo}.",
        f"Specify the {expo} hall banner design.",
        f"Draft the stage and foyer banner brief for the {expo}.",
        f"Outline the {expo} hall banner instructions.",
    ]
    prog_tasks = [
        f"Write the printed programme brief for the {expo}.",
        f"Prepare the visitor programme sheet for our {expo}.",
        f"Specify the {expo} printed programme layout.",
        f"Draft the session programme note for the {expo}.",
        f"Outline the {expo} printed timetable brief.",
    ]
    banner = Part("banner", banner_tasks[p % len(banner_tasks)], keywords=("banner",),
                  report=pick(rng, BANNER_NOTES).format(expo=expo))
    prog = Part("programme", prog_tasks[p % len(prog_tasks)], keywords=("programme",),
                report=pick(rng, PROG_NOTES).format(expo=expo))
    collateral = Part("collateral", f"Prepare the {expo} print collateral: a hall banner and a printed programme.",
                      role="decomposer", pieces=[banner, prog], keywords=("banner", "programme", "collateral"))
    hall = Part("hall", hall_txt[0].upper() + hall_txt[1:] + ".", role="decomposer",
                pieces=[aisle_p, collateral], keywords=("booth", "aisle", "banner", "programme"))
    av = Part("stage", av_txt[0].upper() + av_txt[1:] + ".", keywords=("stage", "briefing"),
              report=pick(rng, STAGE_NOTES).format(expo=expo))
    reqs = _requirement_lines([("Booths", str(booths)), ("Aisles", str(aisles)),
                               ("Chairs", f"{chairs} at {rent} rupees each")])
    return Multi("expo_plan", "Professional Communications", request, [chair_p, hall, av], reqs,
                 figures=dict(chair_cost=chair_cost))


FAMILIES = {
    "trip_budget": trip_budget, "event_terminal": event_terminal, "staged_circuit": staged_circuit,
    "office_move": office_move, "product_launch": product_launch, "data_migration": data_migration,
    "lab_study": lab_study, "garden_plan": garden_plan,
    "conference_logistics": conference_logistics, "maintenance_plan": maintenance_plan,
    "festival_plan": festival_plan, "branch_opening": branch_opening, "expo_plan": expo_plan,
}
