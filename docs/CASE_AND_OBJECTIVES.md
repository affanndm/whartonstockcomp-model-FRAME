# Case and objectives

## Purpose

Preserve Laura Gao's official client facts and the priority of her goals. `configs/case.yaml` is the machine-readable case; this document explains its meaning. Changes to either require checking official competition materials and human approval.

## Plain-English explanation

Laura invests $300,000 at the beginning of 2027 and $150,000 at the beginning of 2028. No further cash enters or leaves the long-term portfolio before 2033. Beginning in 2033, the portfolio must pay $50,000 at the beginning of each year through 2042. These ten fixed nominal payments total $500,000. Outside sponsors, grants, or fees cannot be counted on to meet them. WInS is a separate competition account with $300,000 virtual cash and no 2028 contribution.

## Formal / technical definition

| Date | Long-term cash flow | Event |
| --- | ---: | --- |
| 2027-01-01 | +$300,000 | First contribution |
| 2028-01-01 | +$150,000 | Second and last contribution before 2033 |
| 2031 | $0 | Communicate a 2033 facility-contribution range and confidence level to prospective co-sponsors |
| 2033-01-01 | −$50,000 | Establish operating reserve, make first payment, then determine optional facility contribution |
| Each January 1, 2034–2041 | −$50,000 | Fixed operating payment |
| 2042-01-01 | −$50,000 | Tenth and final operating payment |

At the beginning of 2033 the ordering is: protect all mandatory operations in an operating reserve; pay the first $50,000; then assess an optional facility contribution while preserving flexibility. The facility amount has no predetermined minimum. The operating payments are not inflation adjusted.

Objective order: **primary**—fund the operating commitment with high certainty; **secondary**—maximize a responsible facility contribution; **tertiary**—preserve financial flexibility; **communication**—produce a credible 2031 range for the 2033 facility contribution, with confidence and favorable/unfavorable market context.

## Inputs

Only the case facts above, encoded as dated cash flows. The research target of 99% funding success is a configurable model assumption, not a client fact.

## Outputs

A validated long-term timeline, a nominal $450,000 contribution total, a nominal $500,000 operating commitment, and a separate WInS configuration.

## Assumptions

"Beginning of year" is represented as January 1. The payment on a valuation date is still due until recorded as paid. There are no assumed outside funding sources or added pre-2033 withdrawals.

## Failure modes / limitations

Using end-of-year timing understates the near-term funding need. Mixing WInS P&L into long-term wealth, adding inflation, or promising a fixed facility amount changes the case. A liability present value alone does not establish a safe reserve or funding probability.

## How this affects an investment decision

Every allocation must first protect operations. A facility contribution is considered only from responsible surplus after the reserve and first 2033 payment.

## Implementation status

The dated facts, exact-case validation, nominal totals, WInS separation, and deterministic 2033 pre/post-payment reconciliation are implemented. The flat-rate reserve proxy and V1 conditional PV coverage do not establish a reserve policy, a facility amount, or the probability of making every payment through 2042.
