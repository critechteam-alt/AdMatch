% Bahria University · BS (CS) · Artificial Intelligence
% AdMatch Explained Simply
% The whole project in plain words

# The idea in one paragraph

When you open a shopping app, it shows you ads. Most of them are useless to you: in our data, people clicked only about **7 out of every 100** ads they were shown. AdMatch tries to do better. You tell it six simple things about yourself, it looks at 300 real ads, and it says: "these 5 are the ones you're most likely to click, and here's why." When you change one thing about yourself, you can watch the list change.

# The data: where the knowledge comes from

Taobao (China's biggest shopping site) released a record of **26.5 million times an ad was shown to someone** over 8 days in May 2017, and whether that person clicked it. For each person we also have six values:

| Value | Example |
|---|---|
| Gender | Male / Female |
| Age group | Level 0 to 6 (Taobao gives levels, not exact ages) |
| Consumption level | How much they usually spend: Low / Medium / High |
| Shopping depth | How much they shop: Shallow / Moderate / Deep |
| Student | Yes / No |
| City level | Size or tier of their city: 1 to 4 |

For each ad we know its category, its brand and its price. Everything is anonymous numbers: we don't know that category 6261 is "shoes". That's why the app shows numbers instead of product pictures.

**What we did to the data:**
1. **Kept the 300 most-shown ads.** These are our fixed "catalog": the menu we choose from. That left about 2 million rows.
2. **Missing answers stayed as "Unknown".** Half the people never got a consumption level. Throwing them away would waste half the data, so "Unknown" became an answer of its own.
3. **Prices became 5 ranges**, from ¥2–89 up to ¥331–999, so the model can learn things like "high spenders like the expensive range".
4. **One-hot encoding.** The computer can't read "Female", so every possible answer gets its own on/off switch. There are 488 switches in total, and each row has exactly 10 switched on (6 about the person, 4 about the ad).

# The model: a Factorization Machine, in plain words

Think of the model as a **scorekeeper**. For one person and one ad, it starts at a base score and adds points:

1. **Points for each value on its own.** For example, "students click a bit more" gives +0.1, and "this particular ad is popular" gives +0.3.
2. **Points for each pair of values.** This is the clever part. "High spender" + "expensive ad" might give +0.2, while "low spender" + "expensive ad" gives −0.2. The same ad gets different points for different people. That's what makes it personal.

How does it know the points for each pair? Every value gets a short list of numbers (8 numbers, for example), called an **embedding**. Think of it as the value's "taste profile". The points for a pair = how similar their two taste profiles are (multiply them number by number and add up). If "High spender" and "¥331–999" have similar taste profiles, they get positive points.

Why not just learn a separate number for every pair? There are about 119,000 possible pairs, and most of them almost never appear together in the data. With taste profiles, each value learns from *all* the pairs it appears in. So the model can make a good guess even for a pair it has hardly seen. That's the "factorization" in the name.

Finally, the total score goes through the **sigmoid** function, which squashes any number into a probability between 0% and 100%.

# Training: how the model learns its points

At the start all the points are random tiny numbers. Then, over and over:

1. Take 1,024 real examples (person + ad + clicked or not).
2. The model predicts a click chance for each.
3. Measure how wrong it was with the **loss** (binary cross-entropy). Being confident and wrong is punished heavily.
4. Work out, for every number in the model, "which way should I nudge this to be less wrong?" That's the **gradient**. We worked out the formula ourselves on paper.
5. Nudge every number a little in that direction (**gradient descent**). The size of the nudge is the **learning rate**.

One pass through all the data is an **epoch**. We repeat for a few epochs.

**How do we know our gradient formula is right?** We tested it the slow, obvious way: change each number by a tiny amount, see how much the loss changes, and compare with our formula. They agree to about 10 decimal places. That's the **gradient check**.

**Overfitting:** if the model memorises the training days instead of learning general patterns, it does well on old data and badly on new data. We stop that with **L2 regularisation** (a small penalty for big numbers) and by stopping training at the right time.

# Testing: fair exam, unseen day

We held back the **last day (13 May)** and never let the model see it. That's like an exam paper the student hasn't seen.
- **Days 1–6** to learn and **day 7** to choose the settings: the practice test.
- Then **days 1–7** to learn, and **day 8** once for the final result.

We split by time (not randomly) because in real life you predict tomorrow from yesterday, never the other way around.

**Why not "accuracy"?** If the model just says "nobody ever clicks", it's right 93% of the time and completely useless. So we use:

| Measure | Plain meaning | Perfect / useless |
|---|---|---|
| **AUC** | Pick one ad that was clicked and one that wasn't. How often does the model score the clicked one higher? | 1.0 / 0.5 (coin flip) |
| **Log loss** | Are the percentages honest? If it says 7%, do about 7% click? Lower is better. | 0 / the "always guess the average" value |
| **Precision@5** | For a person, of the 5 ads the model ranks highest, how many did they actually click? | higher is better than a random order |

We compared the model with simpler ideas:
- the same score for every ad
- the most popular ads for everyone
- a simpler model with no pair points (logistic regression)

# The reasons

Because the score is just "base + points + pair points", we can look inside and see which pair gave the most points. If "your consumption level High × price ¥331–999" gave the biggest boost, the reason says: *"People with your consumption level 'High' tend to click ads priced ¥331–999."* The reasons are the model's real arithmetic, not made-up text.

Points that involve only *you* (for example "your gender × your age") are the same for all 300 ads. They lift every ad equally, so they can't change the order, and we leave them out of the reasons.

# The app

A web page (Streamlit). On the left you choose your six values. The middle shows your top 5 ads with the click chance and the reason. Change any value and you see **Before | Now** side by side, with each ad marked 🟢 new, 🔼 moved up, 🔽 moved down, ⚪ same, or ⛔ left the list. Nothing you choose is saved.

# What happened: the results in plain words

**The data:** about 2 million real "ad shown to a person" rows for our 300 ads. People clicked 6.7% of them.

**What the data said before any model:** every single value makes only a small difference. Students click a bit more (7.3% against 6.6%). Young age levels click a bit more (7.8% against 6.1%). Expensive ads get clicked a bit less. Nothing is a big signal on its own.

**The exam (13 May, never seen by the model):**

| Method | AUC (0.5 = coin flip) | Top-5 hit rate |
|---|---|---|
| Random order | 0.50 | 17.3% |
| Most popular ads for everyone | 0.580 | 18.5% |
| Simple model, no pair points | 0.581 | 18.4% |
| **Our Factorization Machine** | **0.582** | **18.6%** |

So:
1. **Clicks can be predicted somewhat.** 0.58 is clearly better than a coin flip.
2. **Most of that comes from the ad itself.** Some ads are just liked by almost everyone, and "show the popular ads" already gets 0.580.
3. **Your six values add only a little on top:** +0.002. We checked with a statistics test (bootstrap) that this small gain is real and not luck. But it is small.
4. **The lists really are personal.** Across 600 different profiles we got 105 different top-5 lists. Changing one value swaps about 1 of the 5 ads. Age group changes the list the most (1.6 ads) and student status the least (0.6).

**Why is the gain small?** Six simple values don't say much about what someone wants *today*. A high-spending woman in a big city might want shoes, a laptop or baby food. Big companies get much better results because they also use what you clicked and bought recently. We left that out on purpose, so that anyone can type in values and get a list.

**One honest flaw:** the model's click chances are a little too high (it says about 7.0% when 6.3% actually happened on the test day). People clicked less as the week went on, and the model learned the average of the whole week.

**Was the hypothesis right?** Partly. Different values *do* give different lists, and they are *slightly* better than the same list for everyone. "Slightly" is the important word, and it's a fine thing to say in a viva: it shows you measured honestly.
