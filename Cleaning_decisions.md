# Cleaning and eligibility

The unit is a booking for at least one guest. Class 1 means a cancellation or no-show. All original labels are preserved.

| Step | Evidence | Decision |
|---|---|---|
| Full file | 119,390 rows and 32 fields. 75,166 kept and 44,224 canceled. | Preserve a byte-for-byte copy. |
| Repetition | 31,994 full-row repetitions after the first occurrences. No booking ID. | Keep all 119,390 at this step. Separate group rooms can look alike. |
| Guests | 180 rows with all counts known and zero. 223 more have children or babies but no adults. | Exclude only the 180, of which 25 were canceled. Keep 119,210. |
| Other values | 715 zero-night records, no invalid dates, fractional counts or negative counts. | Day use and canceled stays are possible. Do not drop these rows automatically. |
| Rates | One ADR of -6.38 and one of 5,400. 2,668 training values outside the training IQR fences. | Flag only. Adjustment or entry error cannot be distinguished. Drop the transaction-derived variable. No price-based exclusions. |
| Missing | 4 child counts, 488 countries, 16,340 agents and 112,593 companies. | Use training-fold medians for numerical columns including the guest total. Use Unknown for country. Agent and company NULL mean inapplicable. Drop both IDs. |
| Meal | The study groups Undefined and SC as no meal. | Represent both with SC. |
| Availability | Status and date reveal outcomes. Assignment, changes, waiting, payments and requests may describe later events. | Exclude those fields and the redundant week number. See the notebook for all 12 names. |
| Inputs | Two row-wise totals use only booking details. | Keep them available for comparison. In Part 2 the winner of that comparison uses guest and night totals in place of adult and weekday-night counts. |
| Split | 83,447 training rows and 35,763 test rows. | Stratified, seed 42. Each file has 22 columns including the label. Preprocessing belongs inside CV. |

The old pipeline dropped 34,999 repetitions after removing columns and excluded two extreme ADR records. Its cancellation share was 27.84%. The revised share is 37.08% (44,199 of 119,210). The difference is a consequence of the eligibility rules. No target was modified.

## Limits of the exercise

Even with separate row indices, 11,062 test rows exactly match full source rows in training. Another way to count overlap is to compare all candidate inputs without the target. That gives 13,107 matches, including the full matches. These checks do not estimate how many bookings truly repeat.

The old split was reconstructed from the supplied code and verified against both original split files. Of the revised test rows, 7,660 appeared in that earlier test file and 17,602 appeared in the earlier training file. Notebook 2 uses only the new training folds for choices. The source paper also documents edits before arrival. This exercise estimates performance on historical records with booking-time fields, with no guarantee of as-entered values or future accuracy.
