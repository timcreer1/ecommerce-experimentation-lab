# Executive decision memo

**Subject:** Ecommerce email campaign effectiveness

**Decision:** Prioritise the men's email campaign for further controlled evaluation.

## 1. Executive summary

A retrospective analysis of a randomised email marketing experiment involving 64,000 customer records found that both email campaigns significantly increased purchase conversion relative to a no-email control.

The men's email campaign generated the strongest observed conversion and revenue effects. Its estimated incremental revenue was $0.770 per assigned customer, compared with $0.424 for the women's campaign.

Under the specified base-case commercial assumptions, the men's campaign also maintained a positive lower contribution confidence bound.

## 2. Evidence supporting the recommendation

| Metric | Men's email | Women's email |
|---|---:|---:|
| Absolute conversion uplift | +0.681 pp | +0.311 pp |
| Relative conversion uplift | +118.8% | +54.3% |
| Incremental revenue/customer | $0.770 | $0.424 |
| Net contribution | $28,491 | $11,221 |
| Lower contribution bound | $14,701 | -$1,725 |

Both primary conversion effects remained significant after Holm correction.

A separate exploratory direct comparison favoured the men's campaign across purchase conversion, website visits and revenue per customer.

## 3. Commercial assessment

Base-case assumptions:

- Eligible customers: 100,000.
- Contribution margin: 50%.
- Variable campaign cost: $0.10 per customer.
- Fixed campaign cost: $0.

The men's campaign supported positive contribution in seven of twelve predefined commercial scenarios, compared with three for the women's campaign.

At the base-case margin, the estimated break-even variable campaign costs were $0.385 and $0.212 per customer respectively.

Using the lower individual 95% bootstrap revenue bounds, these thresholds decreased to approximately $0.247 and $0.083.

Scenario classifications are not probabilities of profitability.

## 4. Recommended next actions

1. Confirm current contribution margins, contact costs and operational constraints.
2. Conduct a new randomised experiment using contemporary customers.
3. Retain purchase conversion as a primary metric and monitor incremental contribution.
4. Introduce guardrails for unsubscribe rates, complaints and longer-term retention.
5. Establish the stopping rule before experiment launch.
6. Treat potential subgroup targeting opportunities as hypotheses requiring further validation.

## 5. Risks and limitations

Historical treatment effects may not generalise to current customers or different campaign creative.

Commercial inputs are hypothetical and exclude unavailable long-term customer outcomes.

No exploratory subgroup interaction survived Holm correction, so the evidence does not justify a personalised campaign allocation policy.

The results support prioritisation for controlled evaluation rather than an unconditional full-scale rollout.
