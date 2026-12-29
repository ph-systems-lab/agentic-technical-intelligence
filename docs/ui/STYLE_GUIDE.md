# UI Style Guide

## Purpose

The Agentic Technical Intelligence Platform is a professional tool for support engineers.
The interface should be calm, readable and focused on investigation outcomes rather than
visual decoration. The visual direction is a minimalist, Linear-inspired dark interface.

Use progressive disclosure: an engineer who wants a quick answer should get one immediately;
an engineer who wants to challenge the agent's conclusions should be able to inspect the evidence.

## Sources of truth

- [Design tokens](../../frontend/src/index.css): exact application colors and font family.
- This guide: shared visual conventions, semantic meaning and interaction principles.
- [Wireframes](wireframes/): layout, hierarchy and component placement.

Generated wireframes are illustrative, not pixel-perfect specifications. Reuse existing
components and tokens. Do not introduce functionality, data fields or navigation solely because
an illustrative wireframe depicts them. Resolve minor visual inconsistencies using this guide.

## Color and typography

Use the existing semantic CSS tokens rather than hard-coded colors in components.

| Token | Purpose |
| --- | --- |
| `sidebar` | Near-black application sidebar |
| `surface` | Main application background |
| `panel` | Cards and content panels |
| `elevated` | Selected navigation and raised surfaces |
| `border` | Subtle borders and dividers |
| `foreground` | Primary text and standard icons |
| `muted` | Secondary text and neutral information |
| `accent`, `accent-hover` | Indigo-blue interaction, navigation and guidance |
| `success` | Green: successful completion |
| `warning` | Amber: warnings and material uncertainty |
| `danger` | Red: errors and failures |
| `guide` | Bright purple: guided tour highlights, popover borders and icons |
| `guide-strong`, `guide-strong-hover` | Purple guided tour actions, such as Next and Finish |
| `guide-surface` | Guided tour popover background |

Keep ordinary surfaces neutral charcoal, without purple tints or decorative gradients.
Use the `guide` tokens only for Demo Mode's instructional overlays, never for ordinary navigation,
actions or investigation content (see [Guided demonstrations](#guided-demonstrations)).
Use indigo for primary actions, selected tabs, evidence links and recommended step numbers.
Reserve green for actual success or verified conclusions, not actions that remain to be taken.
A completed investigation does not necessarily imply a confirmed diagnosis or a resolved issue.
Limitations are neutral by default; use warning styling only when their significance warrants it.
Do not communicate status through color alone.

Use Inter with the existing system font fallbacks. Establish hierarchy through size, weight,
spacing and contrast. Prefer concise headings and readable body text over dense prose.

## Application shell

Use a shared sidebar across application pages:

- Stacked-layer logo and Technical Intelligence branding.
- Investigations: magnifying glass (`Search`).
- New investigation: plus (`Plus`).
- Subtle horizontal divider before Demo mode.
- Demo mode: outlined circular play icon (`CirclePlay`), visible only to authorized operators.
- Bottom section: user identity, role and a separate Log out row.

Use a neutral elevated background for the selected navigation item. Keep icons consistent in
size and stroke weight. Prefer outline icons; use filled or colored indicators for meaningful
status where appropriate. Reuse the existing icon implementation where possible.
Do not add unrelated navigation or administrative sections.

## Shared components

- **Cards:** subtle borders, modest corner radius, consistent padding and clear headings.
- **Buttons:** indigo primary actions, neutral secondary actions, distinct destructive actions.
- **Tabs:** consistent selected styling and alignment; keep surrounding layout stable.
- **Badges:** concise text labels with semantic color where applicable.
- **Expandable rows:** clear labels and chevrons; reveal detail on demand.
- **Spacing:** consistent alignment and gaps; use available screen space without overcrowding.
- **States:** distinguish loading, empty, error, in-progress and completed states clearly.

Prefer shared components over page-specific variations. Avoid decorative shadows, unnecessary
badges, duplicate information and excessive nested cards.

## Investigation detail

The [Overview](wireframes/investigation-overview.png) is the default completed-investigation tab.
Prioritize the diagnosis, qualitative confidence, escalation status, recommended next steps and
limitations. Provide evidence references where supported by the existing report data.
Do not duplicate the findings or dump raw evidence on the Overview.

The [Findings & Evidence](wireframes/investigation-findings-evidence.png) tab separates findings
from unconfirmed hypotheses. Present findings neutrally, as statements with supporting evidence
references, without green check marks. Show supporting evidence through expandable rows, and
provide access to all collected evidence, including evidence that did not support the diagnosis.
Keep detailed evidence collapsed by default. Show source and timestamps where available.

Both tabs share the same application shell, investigation header, status badge and right-hand
Activity timeline. Only the central tab content changes. Use neutral timeline markers for ordinary
events and green for successful completion. Do not imply that a recommended action was executed.

Disclose the diagnosis review only where it changes how the diagnosis should be used. When the
review was unavailable, show an amber "Review unavailable" warning above the diagnosis on both
tabs, and repeat it above evidence opened from a citation, so it stays in view after scrolling. When the diagnosis did not pass review, show no diagnosis; explain that no reliable diagnosis
was found and point to the collected evidence. Do not add a review field or badge to the diagnosis
card, and keep the review separate from confidence. On the tabs, a diagnosis that passed review,
and an investigation without a review outcome, show no review information. The Activity timeline
lists the diagnosis and review steps recorded after evidence collection, in workflow order, and the
final review outcome before the final status; it shows no review when none took place. In the
interface, call it a review, not "semantic validation".

Render actual backend outcomes and evidence. Never invent confidence percentages, tool results,
record counts, timestamps or investigation events to match a wireframe. Preserve existing
investigation behavior and access controls.

### Investigation feedback

Place the accuracy rating controls on the right side of the shared
tab row, above the horizontal divider.

Use three outline icons: ThumbsUp (Correct), Meh (Partially correct)
and ThumbsDown (Incorrect), with accessible labels and tooltips.

Use neutral styling before selection and indigo for the selected rating.
Feedback is voluntary, available on both tabs of completed investigations
and should require only one click to submit a rating.

## Guided demonstrations

The [Demo mode landing page](wireframes/demo-mode.png) uses the ordinary application theme.

The [guided popover reference](wireframes/demo-mode-popover.png) illustrates an intentional
exception: brighter purple highlights and popovers may direct attention during a guided tour.
Keep this styling scoped to instructional overlays, not ordinary navigation or investigation cards.

The guided popover wireframe is a visual reference for the popover and highlighted target
component only. Its surrounding application layout is outdated and must not be reproduced.

- Reuse the shared application shell, sidebar and existing investigation views.
- Do not introduce separate demo navigation, headers, tabs or progress indicators.
- Follow the approved investigation wireframes for the underlying page layout.
- Anchor popovers to real interface elements and actual investigation events.
- Provide consistent tour controls, including a step counter, Next, Skip tour and dismissal.
- Prefer reusable guided tour components across demonstration scenarios.

Demo Mode is an instructional layer over the real application, not a separate application
interface. Demonstrations must preserve existing application behavior and access controls.

## Accessibility and maintenance

- Maintain readable contrast and visible keyboard focus states.
- Use semantic controls, accessible names for icon-only actions and keyboard-operable tabs and disclosures.
- Avoid clipping content; allow scrolling and adapt layouts to narrower viewports.
- Keep one current approved wireframe per distinct view. Use Git history for older versions.
- Update this guide only when shared conventions change; update design tokens centrally.

This is a lightweight style guide, not a separate design system or a requirement to rebuild
existing components. Apply it when implementing or updating the relevant UI.
