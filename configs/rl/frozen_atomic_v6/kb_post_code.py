async def prim_click_buy_now(page):
    """
    Layer: atomic

    Precondition: the browser is already on a WebShop item detail page (/item/<ASIN>...) AND every
    dynamic option axis on that page has already been selected and verified (set with
    prim_press_option and read back with prim_read_item_page so no group shows
    selected=None / '(selected: none)'). This primitive performs NO navigation of its own - it
    commits the CURRENT page, so it is only as correct as the caller's pre-checks.

    Purpose: perform the single irreversible purchase action - click the exact 'Buy Now' button -
    and report where the browser landed. It is the commit half of the WebShop purchase workflow;
    the read-only half is inspect_matching_items.

    Parameters: none (operates on the current page).

    Returns (dict):
        {
          'status': 'purchased' | 'purchase_unverified',
          'url': str,           # final URL; on success it ends with '/done'
          'button_found': bool, # False when no exact 'Buy Now' button exists (nothing clicked)
          'title': str          # page title after the click
        }
        'purchased' means the URL ends with '/done' (the WebShop completion page).
        'purchase_unverified' means either the button was missing or the click happened but the URL
        never became '/done' - treat it as NOT purchased and inspect 'url' before retrying.

    Mechanics observed (IMPORTANT / UNEXPECTED):
        * 'Buy Now' is role='button' with accessible name exactly 'Buy Now'; always pass
          exact=True so an unrelated text line containing 'Buy Now' is never matched.
        * After the click the browser navigates to http://127.0.0.1:8003/done and the page title is
          'Thank You - WebShop' (NOT plain 'WebShop' as an older example claimed). That page carries
          NO order summary, ASIN, title or price, so capture them BEFORE calling this primitive
          (prim_read_item_page / inspect_matching_items) if your receipt needs them.
        * wait_for_load_state('domcontentloaded') was observed to return with the URL already at
          '/done'; a small BOUNDED poll (4 x 250 ms) re-checks the URL in case the navigation
          resolves slightly later. Do not use 'networkidle' or unbounded 'while' loops here.
        * The click is NOT idempotent and NOT recoverable: a second call would attempt a second
          purchase. Call it at most once per item page, and only after a verified option readback.
        * DANGER: an item page whose axes still read '(selected: none)' still renders 'Buy Now' -
          the site does not block the commit client-side, so this primitive cannot protect you.
          If prim_read_item_page shows any group with selected=None (or
          inspect_matching_items returned 'axes_without_selection'), do NOT call this; return an
          'options_required'-style receipt to the caller instead.
        * inspect_matching_items leaves the browser ON the matched item page but with a detail tab
          open, so the URL may carry '&tab=description'/'&tab=overview' when this primitive runs.
          That is harmless (the commit is a plain button click) but the canonical item URL is the
          one reported by prim_read_item_page BEFORE any tab click.

    End-to-end purchase (general case, caller-side chain - there is intentionally no Layer-1
    purchase composite because it was rejected as a duplicate of inspect_matching_items):

        found = await inspect_matching_items(page, query, max_price, keywords, required_options)
        if found['status'] != 'success':
            return found                      # no_match / no_results / options_required
        await page.goto(found['url'])         # re-open the canonical (pre-tab) item URL
        for req in required_options:          # general case: loop every 'axis=value' entry
            ax, val = (req.split('=', 1) + [''])[:2] if '=' in req else ('', req)
            await prim_press_option(page, val.strip(), ax.strip())
        info = await prim_read_item_page(page)
        if [g['axis'] for g in info['option_groups'] if not g['selected']]:
            return {'status': 'options_required', 'axes': ..., 'buy_now_clicked': False}
        commit = await prim_click_buy_now(page)

    Raises: propagates Playwright errors raised by the click itself (e.g. a detached button).

    Example:
        commit = await prim_click_buy_now(page)
        # -> {'status': 'purchased', 'url': 'http://127.0.0.1:8003/done',
        #     'button_found': True, 'title': 'Thank You - WebShop'}

    Usage log:
        * ws_p1k_0110 (SUCCESS): on /item/B08YQKXLVG?q=15x60+HD+Binoculars&page=1&tab=description,
          after prim_press_option(page, '15x60 HD Binoculars', 'Style') returned
          status='selected'/pressed=True, the exact-'Buy Now' click plus
          wait_for_load_state('domcontentloaded') yielded url 'http://127.0.0.1:8003/done' ->
          purchase confirmed. Price/ASIN were read before the commit ($159.99 / B08YQKXLVG) because
          the /done page does not echo them. Single axis 'Style' was the only requirement.
        * ws_p1k_0110: the six Style labels (10x50 HD / 10x50 UHD / 15x60 HD / 15x60 UHD / 8x40 HD /
          8x40 UHD Binoculars) all cost the same displayed price, so pressing an option never
          changed the price recorded in the receipt.
        * ws_p1k_0062 (SUCCESS): on /item/B0943TLW3L?q=...&page=1&tab=overview after
          prim_press_option(page, 'Dracaena', 'Size') returned status='selected'/pressed=True, this
          primitive returned {'status': 'purchased', 'url': 'http://127.0.0.1:8003/done',
          'button_found': True, 'title': 'Thank You - WebShop'}. The receipt's ASIN/title/price
          ($99.99, single 'Size' axis) came from the preceding inspection, exactly as required,
          because /done echoes nothing. One click was enough; no retry was needed.

    Hotfix history:
        * ws_p1k_0110 attempt 1: a Layer-1 composite `purchase_matching_item` that wrapped
          inspect_matching_items + prim_press_option + this primitive was BLOCKED by NoveltyGate as
          a duplicate of the verified `inspect_matching_items` (S_dup=0.878). Do not re-add a
          purchase composite; chain the existing skills at the call site as shown above and use this
          primitive for the commit only.
        * ws_p1k_0062: documentation-only correction - the post-purchase title is
          'Thank You - WebShop', and the pre-commit receipt must be captured from the item page.
    """
    button = page.get_by_role("button", name="Buy Now", exact=True)
    if await button.count() == 0:
        return {
            "status": "purchase_unverified",
            "url": page.url,
            "button_found": False,
            "title": await page.title(),
        }
    await button.first.click()
    await page.wait_for_load_state("domcontentloaded")
    landed = page.url.rstrip("/").endswith("/done")
    for _ in range(4):
        if landed:
            break
        await page.wait_for_timeout(250)
        landed = page.url.rstrip("/").endswith("/done")
    return {
        "status": "purchased" if landed else "purchase_unverified",
        "url": page.url,
        "button_found": True,
        "title": await page.title(),
    }


async def prim_open_search_result(page, label: str, query: str, page_number: int = 1):
    """
    Layer: atomic

    Purpose: From anywhere on the site, deterministically land on a specific search-results page and
    click the result link whose visible text equals `label` (the ASIN shown in the results grid).

    Parameters:
        label (str): exact visible link text of the result, i.e. the ASIN such as 'B0982W8RKZ'.
        query (str): the search query the result belongs to (used to rebuild the results URL).
        page_number (int): which results page the result lives on (1-based).

    Returns (dict):
        opened     -> {"status": "opened", "label": str, "url": str, "title": str}
        not found  -> {"status": "not_found", "label": str, "url": str, "available": [labels...]}

    Mechanics observed (IMPORTANT):
        * Do NOT use the 'Back to Search' link to get back to a result list - its href is '/' (home).
          The reliable route is to re-navigate to '/search_results?q=<query>&page=<n>' (done here).
        * Result links are matched with exact=True, so passing a truncated ASIN will not match.
          On not_found the returned 'available' list lets the caller re-target a real label.
        * After the click the URL looks like /item/<ASIN>?q=<query>&page=<n>.

    Raises: propagates Playwright errors (e.g. navigation failures).

    Example:
        r = await prim_open_search_result(page, "B0982W8RKZ", "Mac", 1)
        # -> {'status': 'opened', 'url': 'http://127.0.0.1:8003/item/B0982W8RKZ?q=Mac&page=1',
        #     'title': 'Mac Bean Case for Samsung Galaxy A12 5G ... - WebShop'}

    Usage log:
        * ws_p1k_0097: used the equivalent click flow successfully to open /item/B0982W8RKZ?q=Mac&page=1;
          the page title then revealed the product name and the body revealed 'Price: $6.99'.
        * ws_p1k_0097: clicking a bare ASIN link (e.g. 'B08ZHP2QQG') was the only way to learn what a
          result is - the grid itself has no titles.
    """
    from urllib.parse import quote_plus

    await page.goto(f"/search_results?q={quote_plus(query)}&page={int(page_number)}")
    await page.wait_for_load_state("networkidle")
    link = page.get_by_role("link", name=label, exact=True)
    if await link.count() == 0:
        available = []
        links = page.get_by_role("link")
        for i in range(await links.count()):
            href = await links.nth(i).get_attribute("href") or ""
            if "/item/" in href:
                available.append((await links.nth(i).inner_text()).strip())
        return {
            "status": "not_found",
            "label": label,
            "url": page.url,
            "available": available,
        }
    await link.first.click()
    await page.wait_for_load_state("networkidle")
    return {
        "status": "opened",
        "label": label,
        "url": page.url,
        "title": await page.title(),
    }


async def prim_press_option(page, option_label: str, axis: str = ""):
    """
    Layer: atomic

    Precondition: the browser is already on a WebShop item detail page (/item/<ASIN>...).
    Page-local: this primitive performs NO navigation (never calls page.goto) and never clicks
    'Buy Now'. It presses exactly ONE option button and verifies the press.

    Purpose: Data-driven option selection on the current item page. Dynamically discover the item's
    option axes (role='group' containers whose aria-label is the axis name, e.g. 'Color', 'Size',
    'Style', 'Flavor Name', 'Fit Type', 'Pack', 'Volume') and press the button whose FULL visible
    label equals option_label case-insensitively. No axis name is hardcoded and no `if/elif` axis
    branch exists.

    Parameters:
        option_label (str): full button text, e.g. 'Dracaena' or 'CELLUP FACIAL CLEANSING BRUSH'.
            Matching is case-insensitive on the FULL label (never a substring), so abbreviated or
            partial text will NOT match.
        axis (str): optional axis name taken from the group's aria-label ('Size', 'Color', ...).
            Pass '' to scan every discovered axis in DOM order and take the first full-label hit.

    Returns (dict):
        {
          'status': 'selected' | 'already_selected' | 'not_offered' | 'selection_unverified',
          'axis': str,        # axis actually used, the raw `axis` argument when nothing resolved
          'option': str,      # label AS RENDERED on the page (use it for later comparisons)
          'pressed': bool,    # True only when aria-pressed verified True
          'url': str,         # may carry '&tab=overview' / '&tab=description' etc.
          'available': {axis: [label, ...]},   # FULL inventory on EVERY branch
        }
        Only 'selected' and 'already_selected' mean the axis now holds the requested value.
        'not_offered' means the label does not exist on this item (use 'available' to re-target).
        'selection_unverified' means the click happened but aria-pressed never became True.

    Mechanics observed (IMPORTANT / UNEXPECTED):
        * Axes are role='group' containers with aria-label == axis name; option buttons carry the
          plain full label as their text. Iterate groups dynamically; never branch on Color/Size.
        * CASE SENSITIVITY PITFALL (documented fix): `page.get_by_role(..., exact=True)` matches the
          accessible NAME case-SENSITIVELY and whole-string, so resolving the button by name alone
          made 'dracaena' fail on a button rendered 'Dracaena'. This primitive therefore first
          inventories every group's button TEXTS and compares casefold()-ed full labels, then
          resolves the clickable locator with the exact RENDERED text. Always prefer passing a
          label copied from 'available' / prim_read_item_page's option_groups (correct casing).
        * 'available' is now the complete {axis: [all labels]} inventory on success too. Older
          builds returned only {'Size': ['Dracaena']} (the chosen label alone) which was useless for
          re-targeting; do not rely on that old shape if you cache results.
        * aria-pressed is 'false' on EVERY option button of an untouched group, so it cannot be used
          to detect a pre-existing server-side selection. It IS reliable after a press: only the
          chosen button becomes aria-pressed='true'. That is what this primitive verifies.
        * Idempotent: when the target button already has aria-pressed='true' it returns
          'already_selected' WITHOUT pressing, so replaying a case never toggles the choice.
        * The press is URL-MUTATING in some builds: on /item/B0943TLW3L the URL went from
          '...&q=...&page=1' to '...&page=1&tab=overview' after pressing 'Dracaena'. Never assert
          that the URL is unchanged, never treat '&tab=...' as an error, and do NOT wait for
          'networkidle' after the press (it can stall).
        * Verification uses a BOUNDED for-loop (up to 4 rounds x 250 ms, early exit). Unbounded
          retry/while constructs are forbidden; a single stale read is the usual cause of a
          spurious 'selection_unverified'.
        * Pressing an option does not change the displayed price (observed: $9.00 before/after on
          /item/B09BW4S48B, $6.99 on /item/B0982W8RKZ, $99.99 on /item/B0943TLW3L).
        * This function returns no 'features'/'description' data and neither does
          prim_read_item_page - those keys do not exist. Use prim_read_item_tab_text for tab text.

    Selecting MULTIPLE requirements (general case): normalize each requirement ('Dracaena' or
    'Size=Dracaena'), call this primitive once per entry, then verify with prim_read_item_page:

        required = ['Size=Dracaena']
        for req in required:
            if '=' in req:
                ax, val = req.split('=', 1)
            else:
                ax, val = '', req
            await prim_press_option(page, val.strip(), ax.strip())
        info = await prim_read_item_page(page)   # check currently_selected / option_groups

    If a caller has NO requirements but prim_read_item_page shows axes with selected=None, do not
    proceed to any irreversible commit: report the unselected axes back instead.

    Raises: propagates Playwright errors on click failure.

    Example:
        r = await prim_press_option(page, 'Dracaena', 'Size')
        # -> {'status': 'selected', 'axis': 'Size', 'option': 'Dracaena', 'pressed': True,
        #     'url': '.../item/B0943TLW3L?q=...&page=1&tab=overview',
        #     'available': {'Size': ['Areca', 'Dracaena', 'Elastica']}}

    Usage log:
        * ws_p1k_0097: selected axis 'Color', option 'Black' on /item/B0982W8RKZ; header became
          'Color: (selected: Black)', summary 'color=Black', price stayed $6.99, URL kept
          '&tab=description'. 'Buy Now' never clicked.
        * ws_p1k_0039: on /item/B09BW4S48B (axis 'Style' offering LAGOM 5 LAYER COTTON PAD /
          CELLUP FACIAL CLEANSING BRUSH / LAGOM TRAVEL KIT, selected: none) the equivalent inline
          press set aria-pressed=True for the requested button and the readback reported
          currently_selected 'style=CELLUP FACIAL CLEANSING BRUSH'; price stayed $9.00 and the URL
          kept '&tab=description'. Re-reading returned the same state (no double press), which is
          why this primitive skips already-pressed buttons.
        * ws_p1k_0062 (SUCCESS): on /item/B0943TLW3L (single axis 'Size' offering Areca / Dracaena /
          Elastica, all $99.99, selected: none) prim_press_option(page, 'Dracaena', 'Size')
          returned status='selected', pressed=True; the URL gained '&tab=overview'; the returned
          'available' contained ONLY {'Size': ['Dracaena']} (old behaviour, now fixed) and the very
          next prim_click_buy_now committed the purchase -> /done. The 'Dracaena' press did not
          change the $99.99 price, and the item's option label casing matched the parsed options.
        * ws_p1k_0062: the caller had to pass the label exactly as rendered ('Dracaena', not
          'dracaena'); with the current implementation casefold matching makes either casing work.

    Hotfix history:
        * ws_p1k_0039 attempt 1: a multi-option atomic referenced this name while it was undefined
          ('prim_select_item_option is not defined').
        * ws_p1k_0039 attempt 2: verification used an unbounded retry construct, rejected by the
          infinite-loop check; replaced with the bounded for-loop below.
        * ws_p1k_0039 attempt 3: the atomic body was 91 code lines (budget 80). Compacted.
        * ws_p1k_0039 attempt 4/5: wrapper skills were blocked as duplicates of prim_read_item_page
          / inspect_matching_items, so multi-option selection stays a caller-side loop.
        * ws_p1k_0062: (a) replaced exact-name resolution with casefold()-ed full-label matching
          against the inventoried button texts (Playwright exact=True is case-SENSITIVE), (b)
          'available' now returns the FULL axis inventory on every branch instead of just the
          chosen label, (c) documented that a press can append '&tab=overview' to the URL.
    """
    label = (option_label or "").strip()
    wanted_axis = (axis or "").strip().lower()
    groups = page.get_by_role("group")
    inventory = []
    available = {}
    for i in range(await groups.count()):
        group = groups.nth(i)
        aria = (
            await group.get_attribute("aria-label") or ""
        ).strip() or f"group_{i + 1}"
        labels = []
        buttons = group.get_by_role("button")
        for j in range(await buttons.count()):
            labels.append((await buttons.nth(j).text_content() or "").strip())
        inventory.append((aria, labels))
        available[aria] = labels
    chosen_index = None
    chosen_axis = ""
    rendered = ""
    for idx in range(len(inventory)):
        aria, labels = inventory[idx]
        if wanted_axis and aria.lower() != wanted_axis:
            continue
        for text in labels:
            if text.casefold() == label.casefold():
                chosen_index = idx
                chosen_axis = aria
                rendered = text
                break
        if chosen_index is not None:
            break
    if chosen_index is None:
        return {
            "status": "not_offered",
            "axis": axis,
            "option": option_label,
            "pressed": False,
            "url": page.url,
            "available": available,
        }
    button = (
        groups.nth(chosen_index).get_by_role("button", name=rendered, exact=True).first
    )
    pressed = (await button.get_attribute("aria-pressed") or "").lower() == "true"
    if pressed:
        return {
            "status": "already_selected",
            "axis": chosen_axis,
            "option": rendered,
            "pressed": True,
            "url": page.url,
            "available": available,
        }
    await button.click()
    verified = False
    for _ in range(4):
        await page.wait_for_timeout(250)
        if (await button.get_attribute("aria-pressed") or "").lower() == "true":
            verified = True
            break
    return {
        "status": "selected" if verified else "selection_unverified",
        "axis": chosen_axis,
        "option": rendered,
        "pressed": verified,
        "url": page.url,
        "available": available,
    }


async def prim_read_item_page(page):
    """
    Layer: atomic

    Precondition: the browser is already on a WebShop item detail page (URL matches /item/<ASIN>).
    This primitive performs NO navigation and never clicks 'Buy Now' - it is read-only.

    Purpose: Read the item header (ASIN, category, rating, title, displayed price) and dynamically
    parse ALL option axes (role='group') together with their clickable option labels and the
    currently selected value of each axis.

    Parameters: none (operates on the current page).

    Returns (dict):
        {
          "url": str,
          "asin": str,
          "title": str,                # page title with the ' - WebShop' suffix removed
          "category": str,             # breadcrumb from the 'ASIN: ... | Category: ... | Rating: ...' line
          "rating": str,               # e.g. '4.7/5.0' -> '4.7'
          "price": str,                # as displayed, e.g. 'Price: $6.99'
          "price_value": float,        # numeric price, None if it could not be parsed
          "option_groups": [ {
                "axis": str,           # from the group's aria-label, e.g. 'Color'
                "selected": str,       # from the 'Axis: (selected: X)' header, None when '(selected: none)'
                "options": [ {"label": str, "pressed": bool}, ... ]
          }, ... ],
          "currently_selected": str    # text after 'Currently selected options:', None when 'none'
        }

    Mechanics observed (IMPORTANT / UNEXPECTED):
        * Option axes are rendered as role='group' containers whose aria-label IS the axis name
          ('Color' in the observed case). Never hardcode Color/Size - iterate the groups; some items
          may have several axes or none.
        * aria-pressed is 'false' on EVERY option button of an untouched group, so it cannot be used
          to infer the selection. The authoritative selection text is the header line
          'Color: (selected: none)' / 'Color: (selected: Black)' and the
          'Currently selected options: none' summary line. Both are parsed here.
        * After an option is pressed (see prim_select_item_option) this function immediately reports
          the new state with no reload needed: group 'selected' becomes 'Black', that button's
          'pressed' becomes True and 'currently_selected' becomes 'color=Black' (lowercased
          'axis=value' form).
        * Price is a plain text line 'Price: $6.99' (no separate DOM node assumption is needed).
        * Option buttons are plain text labels separated by newlines ('Black Purple' -> two buttons).
        * THIS DICT CONTAINS NO 'features' / 'description' KEYS. Calling info.get('features') or
          info.get('description') returns None - that is NOT a parse failure. Tab content only
          exists after clicking a tab, so use
          prim_read_item_tab_text(page, 'Features' | 'Description') for that, and do not assume a
          composite receipt exposes them either - re-read the tabs explicitly.
        * 'url' is page.url at call time, so if a detail tab was opened first it contains '&tab=...'
          (e.g. '?q=Mac&page=1&tab=description'). Call this BEFORE reading tabs if a canonical item
          URL is wanted.
        * Observed on /item/B0982W8RKZ: the single axis 'Color' lists buttons [Black, Purple] and
          the Category breadcrumb uses '›' between segments.

    Raises: propagates Playwright errors if the page is not an item page (no role='main').

    Example:
        info = await prim_read_item_page(page)
        # -> {'asin': 'B0982W8RKZ', 'price_value': 6.99,
        #     'option_groups': [{'axis': 'Color', 'selected': None,
        #                        'options': [{'label': 'Black', 'pressed': False},
        #                                    {'label': 'Purple', 'pressed': False}]}],
        #     'currently_selected': None}

    Usage log:
        * ws_p1k_0097: parsed /item/B0982W8RKZ -> title 'Mac Bean Case ... Tempered Glass Screen
          Protector ...', price '$6.99', asin B0982W8RKZ, rating 4.7, category 'cell phones &
          accessories › cases, holsters & sleeves › basic cases', one axis 'Color' with options
          Black/Purple, currently_selected None. Matches the DOM exactly.
        * ws_p1k_0097: after prim_select_item_option(page, 'Black', 'Color') the same call returned
          option_groups=[{'axis': 'Color', 'selected': 'Black', 'options': [{'label': 'Black',
          'pressed': True}, {'label': 'Purple', 'pressed': False}]}] and currently_selected
          'color=Black', while 'url' still carried '&tab=description'.
        * ws_p1k_0097: a caller mistakenly did info.get('features') / info.get('description') and got
          None - those keys do not exist; use prim_read_item_tab_text instead.
    """
    import re

    main = page.get_by_role("main")
    body = await main.inner_text()
    page_title = re.sub("\\s*-\\s*WebShop\\s*$", "", await page.title())
    asin = None
    category = None
    rating = None
    head = re.search(
        "ASIN:\\s*(\\S+)\\s*\\|\\s*Category:\\s*([^|\\n]*?)\\s*\\|\\s*Rating:\\s*([\\d.]+)",
        body,
    )
    if head:
        asin = head.group(1).strip()
        category = head.group(2).strip()
        rating = head.group(3).strip()
    price_text = None
    price_value = None
    pmath = re.search("Price:\\s*\\$\\s*([\\d,]+(?:\\.\\d+)?)", body)
    if pmath:
        price_text = pmath.group(0).strip()
        price_value = float(pmath.group(1).replace(",", ""))
    axis_selected = {}
    for line in body.split("\n"):
        hm = re.match(
            "^(?P<axis>[^:()]{1,40}):\\s*\\(selected:\\s*(?P<val>[^)]*)\\)\\s*$",
            line.strip(),
        )
        if hm:
            val = hm.group("val").strip()
            axis_selected[hm.group("axis").strip()] = (
                None if val.lower() in ("none", "", "-") else val
            )
    option_groups = []
    groups = main.get_by_role("group")
    for i in range(await groups.count()):
        group = groups.nth(i)
        axis_name = await group.get_attribute("aria-label") or f"group_{i + 1}"
        buttons = group.get_by_role("button")
        options = []
        for j in range(await buttons.count()):
            button = buttons.nth(j)
            label = (await button.inner_text()).strip()
            flag = await button.get_attribute("aria-pressed")
            if flag is None:
                flag = await button.get_attribute("aria-checked")
            if flag is None:
                flag = await button.get_attribute("aria-selected")
            options.append({"label": label, "pressed": str(flag).lower() == "true"})
        option_groups.append(
            {
                "axis": axis_name,
                "selected": axis_selected.get(axis_name),
                "options": options,
            }
        )
    summary = re.search("Currently selected options:\\s*(.*)", body)
    currently_selected = summary.group(1).strip() if summary else ""
    if currently_selected.lower() in ("none", ""):
        currently_selected = None
    return {
        "url": page.url,
        "asin": asin,
        "title": page_title,
        "category": category,
        "rating": rating,
        "price": price_text,
        "price_value": price_value,
        "option_groups": option_groups,
        "currently_selected": currently_selected,
    }


async def prim_check_item_match(
    page, max_price: float, required_keywords: list, required_options: list
):
    """
    Layer: atomic

    Precondition: the browser is on a WebShop item detail page (/item/<ASIN>...). Read-only: this
    primitive never clicks anything except what prim_read_item_page reads (it clicks nothing).

    Purpose: Judge a single already-open item page against a shopping need - price ceiling, title
    keywords, and dynamic option-axis availability - and return a compact verdict plus the parsed
    item info. It is the reusable 'matching' half of the composite inspection workflow.

    Parameters:
        max_price (float): inclusive price ceiling in dollars, e.g. 20.0.
        required_keywords (list[str]): phrases that must all be satisfied by the product TITLE.
            Case-insensitive and TOKEN-based: every whitespace-separated word of a phrase must appear
            somewhere in the title, so "glass screen" matches "Tempered Glass Screen Protector".
            Pass [] for no keyword constraint.
        required_options (list[str]): dynamic option-axis requirements, each entry either a bare
            option label ("Black") or an explicit 'axis=value' pair ("Color=Black"). Matching is
            case-insensitive on the FULL label. Pass [] to accept any options. A dict is rejected.

    Returns (dict):
        {
          "status": "match" | "options_missing" | "out_of_budget" | "keyword_mismatch",
          "info": {...},              # exactly the dict returned by prim_read_item_page
          "matched_options": [ {"axis": str, "option": str}, ... ],
          "missing_options": [str, ...],   # the raw requirement entries not satisfied
          "reason": str               # human-readable explanation (absent for "match")
        }
        Check status in this order of interest: "match" is the only success value; "options_missing"
        means price+keywords passed but the item lacks a requested option (a near miss worth
        reporting); "out_of_budget" and "keyword_mismatch" mean the candidate should be skipped.

    Mechanics observed (IMPORTANT):
        * An unparsable price (info['price_value'] is None) is treated as out_of_budget so callers
          skip the candidate instead of crashing.
        * Keyword matching is intentionally loose (token containment) because titles are long and
          word order varies; it can still admit false positives, so the caller should surface the
          full title in its receipt for human review.
        * Option labels must match the FULL option text of a discovered role='group' axis; axis
          equality is only enforced for 'axis=value' entries.

    Raises:
        TypeError: if required_keywords or required_options is a dict (iterating a dict silently
            yields only keys, which would break matching).

    Example:
        v = await prim_check_item_match(page, 20.0, ["tempered glass"], ["Color=Black"])
        # -> {'status': 'match', 'info': {...'price_value': 6.99...},
        #     'matched_options': [{'axis': 'Color', 'option': 'Black'}], 'missing_options': []}

    Usage log:
        * ws_p1k_0097: on /item/B0982W8RKZ with (20.0, ["tempered glass"], ["Color=Black"]) the
          equivalent inline logic returned a match: title contained 'Tempered Glass Screen
          Protector', price 6.99 <= 20, axis 'Color' offered 'Black'. The item was never purchased.
    """
    if isinstance(required_keywords, dict) or isinstance(required_options, dict):
        raise TypeError(
            "required_keywords / required_options must be lists of strings, not dicts"
        )
    info = await prim_read_item_page(page)
    if info["price_value"] is None:
        return {
            "status": "out_of_budget",
            "info": info,
            "matched_options": [],
            "missing_options": [],
            "reason": "price could not be parsed from the page",
        }
    if info["price_value"] > float(max_price):
        return {
            "status": "out_of_budget",
            "info": info,
            "matched_options": [],
            "missing_options": [],
            "reason": f"price {info['price']} exceeds ceiling {max_price}",
        }
    haystack = (info["title"] or "").lower()
    for keyword in required_keywords or []:
        for token in str(keyword).lower().split():
            if token not in haystack:
                return {
                    "status": "keyword_mismatch",
                    "info": info,
                    "matched_options": [],
                    "missing_options": [],
                    "reason": f"title lacks keyword token '{token}'",
                }
    matched_options = []
    missing_options = []
    for entry in required_options or []:
        raw = str(entry)
        if "=" in raw:
            axis_part, value_part = raw.split("=", 1)
            wanted_axis = axis_part.strip().lower()
            wanted_value = value_part.strip().lower()
        else:
            wanted_axis = None
            wanted_value = raw.strip().lower()
        hit = None
        for group in info["option_groups"]:
            if wanted_axis is not None and (group["axis"] or "").lower() != wanted_axis:
                continue
            if any(
                (o["label"] or "").lower() == wanted_value for o in group["options"]
            ):
                hit = group
                break
        if hit is None:
            missing_options.append(raw)
        else:
            matched_options.append({"axis": hit["axis"], "option": wanted_value})
    if missing_options:
        return {
            "status": "options_missing",
            "info": info,
            "matched_options": matched_options,
            "missing_options": missing_options,
            "reason": "price and keywords match, but required options are not offered on this item",
        }
    return {
        "status": "match",
        "info": info,
        "matched_options": matched_options,
        "missing_options": [],
    }


async def prim_read_item_tab_text(page, tab_name: str):
    """
    Layer: atomic

    Precondition: the browser is on a WebShop item detail page (/item/<ASIN>...).

    Purpose: Click one of the item's detail tabs ('Features' or 'Description') and return the TEXT
    of that section only (not the whole page). Read-only: 'Buy Now' is never clicked.

    Parameters:
        tab_name (str): the tab link text, e.g. 'Features' or 'Description' (exact match).

    Returns (dict):
        {"tab": str, "found": bool, "text": str, "url": str}
        found=False when no such tab link/button exists on the page (text is then "").

    Mechanics observed (IMPORTANT):
        * The tabs are role='link' (a role='button' fallback is attempted) and clicking one performs
          a navigation: the URL gains a '&tab=features' / '&tab=description' query parameter.
        * The rendered main text contains the tab bar as two consecutive lines 'Features' then
          'Description'. The section body starts on the line AFTER that pair (and after a repeated
          section header, e.g. a second 'Features' line) and ends right before the 'Buy Now' line.
          This primitive parses exactly that region.
        * Some items have an EMPTY Description section (observed) - an empty string is a valid,
          successful result, not an error. Do not treat '' as a failure.
        * USE THIS PRIMITIVE rather than slicing role='main' inner_text() yourself: a naive
          'split("Features\\nDescription\\n")' slice keeps the trailing 'Buy Now' button label in the
          returned string (observed: the hand-rolled text ended with 'Buy Now'), whereas this
          function stops before it. For an item with no description the Description tab renders as
          just the header, so the correct result there is ''.
        * Because clicking a tab mutates the URL, call prim_read_item_page BEFORE reading tabs if you
          want the canonical (pre-tab) item URL in your receipt.
        * Safe to call repeatedly / on an already-active tab: it simply re-clicks and re-parses.

    Raises: propagates Playwright errors on navigation failure.

    Example:
        feats = await prim_read_item_tab_text(page, "Features")
        # -> {'tab': 'Features', 'found': True,
        #     'text': 'Protection】Whole body double protection structure ... Serviceability】MacBean
        #              comes with a lifetime warranty and friendly support when you need it', ...}
        desc = await prim_read_item_tab_text(page, "Description")
        # -> {'tab': 'Description', 'found': True, 'text': '', ...}   # empty description observed

    Usage log:
        * ws_p1k_0097: 'Features' returned 4 bullet paragraphs (Protection/Designability/
          Perfectibility/Serviceability) confirming a tempered-glass screen protector; 'Description'
          returned ''. Both clicks changed the URL to include &tab=..., as documented.
        * ws_p1k_0097: called again after inspect_matching_items had already left the browser on the
          Description tab - still works (it simply re-clicks the tab) and still returns the clean
          section text without the 'Buy Now' label.

    Hotfix history:
        * Documentation only: added the explicit warning that hand-rolled main-text slicing leaks
          'Buy Now' into the result, observed while re-verifying /item/B0982W8RKZ.
    """
    import re

    main = page.get_by_role("main")
    tab = main.get_by_role("link", name=tab_name, exact=True)
    if await tab.count() == 0:
        tab = main.get_by_role("button", name=tab_name, exact=True)
    if await tab.count() == 0:
        return {"tab": tab_name, "found": False, "text": "", "url": page.url}
    await tab.first.click()
    await page.wait_for_load_state("networkidle")
    body = await main.inner_text()
    lines = [line.strip() for line in body.split("\n")]
    start = None
    for i in range(len(lines) - 1):
        if lines[i].lower() == "features" and lines[i + 1].lower() == "description":
            start = i + 2
            break
    if start is None:
        return {"tab": tab_name, "found": True, "text": "", "url": page.url}
    rest = lines[start:]
    if rest and rest[0].lower() == tab_name.lower():
        rest = rest[1:]
    content = []
    for line in rest:
        if re.match("(?i)^buy now\\b", line):
            break
        content.append(line)
    return {
        "tab": tab_name,
        "found": True,
        "text": "\n".join([c for c in content if c]).strip(),
        "url": page.url,
    }


async def prim_search_products(page, query: str, page_number: int = 1):
    """
    Layer: atomic

    Purpose: Run a WebShop product search from the homepage and return the result links on one
    results page (label text + href), plus whether a next results page exists.

    Navigation: starts deterministically with page.goto("/") (the Search page), fills the
    'Search' textbox, clicks the 'Search' button and waits for networkidle.

    Parameters:
        query (str): search terms, e.g. "Mac".
        page_number (int): 1-based results page to land on. Pages after the first are reached by
            repeatedly clicking the 'Next >' link (its href is /search_results?q=<query>&page=N).

    Returns (dict):
        {
          "url": str,            # e.g. /search_results?q=Mac&page=1
          "query": str,
          "page": int,
          "results": [ {"label": str, "href": str}, ... ],   # only links whose href contains '/item/'
          "has_next": bool        # True if a 'Next >' link is present
        }

    Mechanics observed (IMPORTANT):
        * The results grid renders ONLY the bare ASIN as the link text (e.g. 'B0982W8RKZ'); it shows
          NO product title and NO price. You must open an item page (/item/<ASIN>) to learn the
          title/price. Filtering by price/keywords is therefore impossible on this page.
        * The results page also contains 'Back to Search' links (href '/') and a 'Next >' link
          (href '/search_results?q=...&page=N'). They are filtered out here because their href does
          not contain '/item/'. 'Back to Search' goes to the HOME page, NOT back to the result list.
        * Search results are paged (about 10 items per page in this build).

    Raises: propagates Playwright errors if the Search textbox/button is not found.

    Example:
        listing = await prim_search_products(page, "Mac")
        # -> {'url': '.../search_results?q=Mac&page=1',
        #     'results': [{'label': 'B08ZHP2QQG', 'href': '/item/B08ZHP2QQG?q=Mac&page=1'}, ...],
        #     'has_next': True}

    Usage log:
        * ws_p1k_0097: prim_search_products(page, "Mac") equivalent -> 10 /item/ links returned on
          page 1 (B08ZHP2QQG, B0982W8RKZ, B09HK6JF63, ...), has_next=True. Worked reliably; note the
          first result (B08ZHP2QQG) was actually a seasoning mix, so search relevance is loose and
          candidates must be inspected one by one.
    """
    import re

    await page.goto("/")
    await page.get_by_role("textbox", name="Search").fill(query)
    await page.get_by_role("button", name="Search").click()
    await page.wait_for_load_state("networkidle")
    for _ in range(max(int(page_number) - 1, 0)):
        nxt = page.get_by_role("link", name=re.compile("Next\\s*>", re.I))
        if await nxt.count() == 0:
            break
        await nxt.first.click()
        await page.wait_for_load_state("networkidle")
    results = []
    links = page.get_by_role("link")
    for i in range(await links.count()):
        href = await links.nth(i).get_attribute("href") or ""
        if "/item/" in href:
            label = (await links.nth(i).inner_text()).strip()
            results.append({"label": label, "href": href})
    nxt = page.get_by_role("link", name=re.compile("Next\\s*>", re.I))
    return {
        "url": page.url,
        "query": query,
        "page": int(page_number),
        "results": results,
        "has_next": await nxt.count() > 0,
    }


async def inspect_matching_items(
    page,
    query: str,
    max_price: float,
    required_keywords: list,
    required_options: list,
    max_candidates: int = 12,
):
    """
    Layer: composite

    Purpose: Answer a read-only shopping-inspection need end to end: search WebShop for `query`,
    walk result pages, open candidate items, keep the first item whose price is <= max_price AND
    whose title satisfies every required keyword AND which offers every required option, then return
    a structured receipt with Title, displayed Price, dynamically parsed option axes, the Features
    tab text and the Description tab text. 'Buy Now' is NEVER clicked.

    Precondition / navigation: performs its own deterministic navigation (prim_search_products
    starts at page.goto("/")), so the caller may start from any page.

    Parameters:
        query (str): search terms, e.g. "Mac".
        max_price (float): inclusive price ceiling in dollars, e.g. 20.0.
        required_keywords (list[str]): title phrases; matching is case-insensitive and token-based
            ("glass screen" matches "Tempered Glass Screen Protector"). Pass [] for none.
        required_options (list[str]): option-axis requirements, e.g. ["Color=Black"] or ["Black"].
            Case-insensitive on the full option label; pass [] to accept any options. A dict raises
            TypeError (iterating a dict silently yields keys and breaks selection).
        max_candidates (int): how many result ASINs to probe before giving up (default 12).

    Returns (dict) with a stable status field:
        "success"          -> query, url (pre-tab item URL), asin, title, price, price_value,
                              category, rating, option_groups, currently_selected, matched_options,
                              axes_without_selection, candidates_checked, features, description,
                              buy_now_clicked=False
        "options_required" -> price+keywords matched but the best candidate lacks a required option;
                              includes option_groups, matched_options, missing_options, reason.
                              The caller should choose another value/item (or relax requirements).
        "no_match"         -> no candidate satisfied price + keywords.
        "no_results"       -> the search returned no /item/ links at all.

    Mechanics observed:
        * The results grid shows only ASIN strings (no title/price), so every candidate must be
          opened; this is why max_candidates bounds the probing.
        * Search relevance is loose: for "Mac" the first result was a seasoning mix, so several
          candidates may be skipped before a real match.
        * Missing an option is reported as a near miss instead of an error, and the first near miss is
          returned if no full match is found.
        * Reading the tabs mutates the URL (&tab=...), which is why 'url' is captured before them.
        * An empty Description section is a valid result ('' not an error).

    Raises:
        TypeError: if required_keywords or required_options is a dict.

    Example:
        r = await inspect_matching_items(page, "Mac", 20.0, ["tempered glass"], ["Color=Black"])
        # -> {'status': 'success', 'title': 'Mac Bean Case for Samsung Galaxy A12 5G Case with
        #     Tempered Glass Screen Protector, ...', 'price': 'Price: $6.99', 'price_value': 6.99,
        #     'option_groups': [{'axis': 'Color', 'selected': None,
        #                        'options': [{'label': 'Black', ...}, {'label': 'Purple', ...}]}],
        #     'matched_options': [{'axis': 'Color', 'option': 'black'}],
        #     'features': 'Protection】Whole body ... Serviceability】...', 'description': '',
        #     'buy_now_clicked': False}

    Usage log:
        * ws_p1k_0097 (mac, glass screen / tempered glass, color Black, < $20): the manual equivalent
          searched "Mac", skipped B08ZHP2QQG (seasoning mix), opened B0982W8RKZ and found 'Mac Bean
          Case ... Tempered Glass Screen Protector', $6.99, axis Color with Black/Purple, selection
          none -> this composite reproduces that outcome with status='success'.

    Hotfix history:
        * Initial version had a 116-line body (Layer-1 budget is 100). The price/keyword/option
          matching block was extracted into the atomic primitive prim_check_item_match, and the probe
          limit was promoted to the `max_candidates` parameter; the composite now only loops
          candidates and assembles the receipt.
    """
    if isinstance(required_keywords, dict) or isinstance(required_options, dict):
        raise TypeError(
            "required_keywords / required_options must be lists of strings, not dicts"
        )
    limit = int(max_candidates)
    candidates = []
    for page_number in (1, 2):
        listing = await prim_search_products(page, query, page_number)
        for result in listing["results"]:
            candidates.append({"label": result["label"], "page": page_number})
        if not listing["has_next"] or len(candidates) >= limit:
            break
    if not candidates:
        return {
            "status": "no_results",
            "query": query,
            "url": page.url,
            "candidates_checked": 0,
        }
    checked = 0
    near_miss = None
    for candidate in candidates[:limit]:
        opened = await prim_open_search_result(
            page, candidate["label"], query, candidate["page"]
        )
        if opened["status"] != "opened":
            continue
        verdict = await prim_check_item_match(
            page, max_price, required_keywords, required_options
        )
        checked += 1
        info = verdict["info"]
        if verdict["status"] == "match":
            features = await prim_read_item_tab_text(page, "Features")
            description = await prim_read_item_tab_text(page, "Description")
            return {
                "status": "success",
                "query": query,
                "url": info["url"],
                "asin": info["asin"],
                "title": info["title"],
                "price": info["price"],
                "price_value": info["price_value"],
                "category": info["category"],
                "rating": info["rating"],
                "option_groups": info["option_groups"],
                "currently_selected": info["currently_selected"],
                "matched_options": verdict["matched_options"],
                "axes_without_selection": [
                    g["axis"] for g in info["option_groups"] if not g["selected"]
                ],
                "features": features["text"],
                "description": description["text"],
                "candidates_checked": checked,
                "buy_now_clicked": False,
            }
        if verdict["status"] == "options_missing" and near_miss is None:
            near_miss = {
                "status": "options_required",
                "query": query,
                "url": info["url"],
                "asin": info["asin"],
                "title": info["title"],
                "price": info["price"],
                "price_value": info["price_value"],
                "category": info["category"],
                "rating": info["rating"],
                "option_groups": info["option_groups"],
                "currently_selected": info["currently_selected"],
                "matched_options": verdict["matched_options"],
                "missing_options": verdict["missing_options"],
                "reason": verdict["reason"],
                "buy_now_clicked": False,
            }
    if near_miss is not None:
        near_miss["candidates_checked"] = checked
        return near_miss
    return {
        "status": "no_match",
        "query": query,
        "url": page.url,
        "candidates_checked": checked,
        "reason": "no candidate satisfied the price ceiling and keyword requirements",
    }
