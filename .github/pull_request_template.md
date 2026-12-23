<!-- One or two plain sentences: what this is and what it does. -->

<!-- Keep this section if the code in variants/, nn/, training/ or benchmark/protocol.py changes, otherwise delete it. -->

## Checked against

- Paper: <!-- link, and the section or equation -->
- Official code: <!-- link to the file at a commit, or "none" and why -->
- Other implementation: <!-- link, or "none" and where you looked -->
- Compared: <!-- loss, gradients, masks, schedules: the numbers of both sides -->
- Differences: <!-- every one that remains, or "none" -->
- Not checked: <!-- what you did not compare, or "nothing" -->

<!-- Keep this section if results or default settings change, otherwise delete it.
     Not from a sweep? Replace the lines with "- Not tuned: <reason>", and say it next to the numbers too. -->

## Tuning

- Sweep: <!-- `jepalib sweep ... --val_split dev`, one line per variant, all with the same --num_trials -->
- Confirmed on seeds: <!-- seeds that the sweep did not use -->
- Best: <!-- sweep.json of every sweep, in a ```json block -->
