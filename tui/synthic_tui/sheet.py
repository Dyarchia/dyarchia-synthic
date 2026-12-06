"""The stylesheet of the interface: sizes, spacing and which theme colour each widget wears."""

SHEET = """
    Screen { layout: vertical; background: $background; color: $ink; padding: 1 2 0 2; overflow: hidden; }
    Static, Rule, VerticalScroll, HorizontalScroll, Vertical, Horizontal { background: transparent; }
    VerticalScroll { scrollbar-size-vertical: 1; }
    HorizontalScroll { scrollbar-size-horizontal: 1; }

    .tab { width: auto; margin-right: 1; padding: 0 1; color: $ink-muted; }
    .tab:hover { color: $ink; background: $ground-hover; }
    .tab.active { color: $accent; text-style: bold; background: $ground-selected; }
    #stats { width: 1fr; }
    .empty { height: 1; color: $ink-faint; text-wrap: nowrap; text-overflow: ellipsis; }
    #views { height: 1fr; min-height: 3; }
    #views.veiled { opacity: 45%; }
    View { height: 1fr; }

    .head { height: 1; }
    .rule { height: 1; margin: 0; color: $hairline; }
    .entry { height: auto; }
    .entry.gap { margin-top: 1; }
    .entry.user { background: $ground-raised; }
    .entry.tool { text-wrap: nowrap; text-overflow: ellipsis; }
    .lane .entry.tool, .centre .entry.tool { height: 1; }
    .entry.selected, .row.selected, .card.selected { background: $ground-selected; }

    .side { width: 24; margin-right: 2; }
    .card { height: 2; margin-bottom: 1; }
    .centre { width: 1fr; }
    .dock { width: 36%; min-width: 34; max-width: 104; margin-left: 2; }
    .dock.wide { width: 34%; min-width: 36; }
    .detail-body { height: 1fr; }
    .detail-text { height: auto; }
    Meters { height: 6; margin-top: 1; max-width: 48; }

    .totals { height: 3; margin-bottom: 1; }
    .fleet { height: 1fr; }
    .lane { width: 1fr; min-width: 26; margin-right: 2; }
    .lane:last-child { margin-right: 0; }
    FleetHead { height: 3; }

    .table { width: 1fr; }
    .rows { height: 1fr; }
    .row { height: 1; }

    #roster { height: 1; margin-top: 1; display: none; }
    #ask { height: auto; max-height: 8; margin-top: 1; display: none; }
    #notice { height: auto; margin-top: 1; display: none; }
    #notice.help { background: $ground-raised; padding: 0 1; }
    #notice-scroll { height: auto; max-height: 35vh; }
    #notice-text { height: auto; color: $ink-muted; }
    #notice.bad #notice-text { color: $down; }
    #notice-more { height: 1; color: $ink-faint; display: none; }
    #menu {
        height: auto; max-height: 12; max-width: 96; margin-top: 1; padding: 0 1; display: none;
        background: $ground-raised; border: none;
    }
    #menu.commands { max-width: 72; }
    #menu > .option-list--option-highlighted { background: $ground-selected; color: $ink; text-style: none; }
    #entry { height: 2; margin-top: 1; border-bottom: solid $line-control; }
    #entry.under { margin-top: 0; }
    #prompt { width: auto; color: $ink-muted; }
    #box, #box:focus { width: 1fr; height: 1; padding: 0; border: none; background: transparent; }
    #box > .input--placeholder, #box > .input--suggestion { color: $ink-faint; }
    #status { height: 1; }
    """
