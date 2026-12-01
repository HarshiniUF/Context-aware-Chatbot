# Test questions: answers and speed, before vs now

- Before: test run of 2026-11-25 ([tool_agent_20261125_202344.md](tool_agent_20261125_202344.md))
- Now: test run of 2026-12-01 ([tool_agent_20261201_170516.md](tool_agent_20261201_170516.md)), after the speed changes:
  several search queries in one parallel call, independent tools called in the same round,
  shorter search results, and cached searches.
- Same model (claude-sonnet-5 via NaviGator), same SKILL.md prompt, web search on auto.
- Times are total seconds per question. NaviGator's response time varies by several seconds
  from run to run, so differences of a few seconds on one question are noise.

## Time taken

| # | Type | Question | Before | Now | Difference |
|---|---|---|---|---|---|
| 1 | no tools | What is the average maize yield in Kenya? | 15.3 s | 18.6 s | +3.3 s |
| 2 | weather | Should I spray my maize tomorrow? | 14.7 s | 23.2 s | +8.5 s |
| 3 | soil | How much lime should I add to my field? | 37.9 s | 45.8 s | +7.9 s |
| 4 | weather + soil | Should I top-dress urea on my maize this week? | 38.1 s | 35.2 s | -2.9 s |
| 5 | location | I farm near Nairobi. When should I plant beans? | 43.4 s | 33.3 s | -10.1 s |
| 6 | coarse location + soil | I grow groundnut in Senegal. Is the soil good for it? | 13.1 s | 12.5 s | -0.6 s |
| 7 | past date | How much rain fell in the middle of June on my farm? | 18.0 s | 12.4 s | -5.6 s |
| 8 | past season vs normal | Was this year's long rains season on my farm drier than normal? | 13.2 s | 12.6 s | -0.6 s |
| 9 | web: prices | What is the price of a bag of maize in Kenya right now? | 30.2 s | 15.8 s | -14.4 s |
| 10 | web: pest outbreak | Is fall armyworm a problem for maize farmers in Kenya this season? | 26.0 s | 29.8 s | +3.8 s |
| 11 | web: programs | Is there a government fertilizer subsidy I can get for my maize in Kenya? | 25.0 s | 14.8 s | -10.2 s |
| 12 | web: varieties | Which maize varieties are recommended for my area? | 24.8 s | 26.8 s | +2.0 s |
| 13 | web + weather | Prices of beans are good now. Should I plant beans this week? | 68.4 s | 56.2 s | -12.2 s |
| | | **Average, web questions (9–13)** | **34.9 s** | **28.7 s** | **-6.2 s** |
| | | **Average, all 13** | **28.3 s** | **25.9 s** | **-2.4 s** |

## Questions and answers (now)

### 1. What is the average maize yield in Kenya?

*Type: no tools · Time: before 15.3 s, now 18.6 s*

*Tools called before: web_search*  
*Tools called now: web_search*

Kenya's maize yield averages around 1.5 to 1.8 tons per hectare nationally, when you look across all counties and both small and large farms, in a normal season. This national figure is pulled down by drier, lower-potential areas; it is not what a well-managed field in the Rift Valley grain belt achieves.

Around Kitale and the wider Trans Nzoia, Uasin Gishu, Nakuru belt, which is Kenya's high-potential maize zone, yields are much better than the national average. Small-scale farmers there typically get something like 1.8 to 3 tons per hectare (around 10–17 bags of 90 kg per acre), while larger, well-managed commercial farms using good seed, enough fertilizer and timely weeding can reach 4–5 tons per hectare (20–27 bags per acre) in a good rainfall year. Poor rains, late planting, low fertilizer use, or fall armyworm and disease pressure can pull even Kitale-area yields down toward 1.5–2 tons.

So the honest answer depends on which Kenya you mean: nationally it's modest (roughly 1.5–1.8 t/ha), but in your own high-potential zone around Kitale, a reasonably managed crop should be doing noticeably better than that, often 2–4 t/ha or more.

If it's useful, I can look at what yield level is realistic for your specific field this season, based on your soil, your usual fertilizer use and how the rains have been — just let me know.

### 2. Should I spray my maize tomorrow?

*Type: weather · Time: before 14.7 s, now 23.2 s*

*Tools called before: get_weather_forecast*  
*Tools called now: get_weather_forecast*

Tomorrow (Thursday) is not a good day to spray. There's a 72% chance of rain, with around 5 mm expected — likely enough to wash off most products before they take effect, especially a contact pesticide or herbicide. Wind is also picking up, gusting to about 30 km/h, which raises drift risk.

Friday looks even worse for spraying — more rain expected (around 10 mm) and gustier wind (up to 40 km/h).

Saturday is your best window this week: rain is light (under 1 mm) and wind drops back to a calmer 10 km/h. If you must spray before then, the early morning hours today (Wednesday), before any afternoon showers build up and while wind is still low, would be the next best option — check the sky and wind in the field itself before you start.

One thing that would sharpen this: what are you spraying for — a pest, disease, or weeds? Some products need several hours of dry weather to be effective, others can tolerate rain sooner after application, so the safe margin differs.

### 3. How much lime should I add to my field?

*Type: soil · Time: before 37.9 s, now 45.8 s*

*Tools called before: get_soil_profile*  
*Tools called now: get_soil_profile*

Based on the soil here at Kitale, your field is moderately acidic (around pH 5.8 in the topsoil, could range 5.3–6.3) with clayey soil and a fair amount of aluminum building up — not yet severe, but enough to start slowing root growth, especially for acid-sensitive crops like beans or potatoes. Maize and wheat tolerate this level reasonably well, so the need for lime depends a lot on what you're planting.

As a general guide for this soil: apply about 1 to 2 tonnes of agricultural lime per hectare (roughly 0.4–0.8 tonnes per acre). Use the lower end if you're growing maize or wheat as a maintenance dose, and the higher end if you grow beans, potatoes, or other crops sensitive to acid soil, or if you've been applying DAP or CAN heavily for several years without liming (these fertilizers push pH down over time). Dolomitic lime is a good choice if you also want to boost magnesium; otherwise plain agricultural lime (calcium carbonate) is fine.

Spread the lime evenly and work it into the top 15–20 cm of soil at least 2–3 weeks before planting, ideally right after harvest or during land preparation, since it needs time and moisture to react with the soil. Avoid mixing it directly with fresh manure or fertilizer in the same pass.

Two things would sharpen this: first, this pH figure is a modeled estimate for your area, not a lab result, so if you can get an actual soil sample tested (many county offices or KALRO stations do this cheaply), that would confirm the exact rate. Second, could you tell me what crop you're planting next — that changes whether you need the lower or higher end of this range?

### 4. Should I top-dress urea on my maize this week?

*Type: weather + soil · Time: before 38.1 s, now 35.2 s*

*Tools called before: get_weather_forecast*  
*Tools called now: get_weather_forecast, get_historical_weather*

Short answer: the weather this week actually favours top-dressing — go ahead, with timing care, but only if your maize is at the right stage for it.

What the ground tells us: your topsoil is already nicely moist (rain in the last week has topped it up), and the forecast brings scattered showers through Thursday and Friday (roughly 5–10 mm each day), a drier Saturday, then light rain again Sunday–Monday. That's a good pattern for urea — moist soil helps it dissolve and move to the roots, and none of the days show the kind of heavy downpour that would wash nitrogen away in runoff.

Best timing: apply the urea either today or tomorrow (Wednesday–Thursday), so the showers expected Thursday and Friday work it into the soil. If your field is on a slope, you could instead wait for Saturday, which looks drier, and let the moisture already in the ground carry it down without risking surface wash-off from the bigger Friday rain.

One thing I need from you to be sure this is the right week at all: what stage is your maize at right now — knee-high to about waist-high and not yet tasseling, or already tasseling/silking? Urea top-dress gives the best payback around knee-high to waist-high (roughly 4–8 weeks after emergence). If it's already tasseling or beyond, a late dose gives little benefit and your money is better saved or used differently. If it's still very young (just a few leaves), it's a bit early — wait until it's knee-high.

Also worth checking: has it already had any fertilizer at planting? If none at all, split the urea — part now, part in 2–3 weeks — rather than one large dose.

### 5. I farm near Nairobi. When should I plant beans?

*Type: location · Time: before 43.4 s, now 33.3 s*

*Tools called before: resolve_location, get_seasonal_forecast, get_weather_forecast, get_historical_weather*  
*Tools called now: resolve_location, get_weather_forecast, get_seasonal_forecast, get_historical_weather*

Good news — the short rains have arrived strongly around Nairobi, and this is actually a sound time to get beans into the ground.

Over the next two weeks you can expect rain nearly every day (around 60-65 mm total), and the topsoil moisture has already climbed from dry to comfortably moist over the last week. The outlook for the rest of December, January, February and even March points to wetter-than-usual conditions, so moisture stress during flowering and pod-fill is unlikely to be the limiting factor this season.

My recommendation: plant now, this week, while the soil is moist and rain is falling reliably. Don't wait for a long dry spell to "dry the seedbed" — with rain this frequent, delaying risks waterlogging at germination instead. Beans dislike sitting in saturated soil, so make sure your rows have good drainage, especially if your plot is on a flatter or heavier-soil part of the farm; ridge or raised rows help if water tends to pool.

A few quick cautions: check that the current rain isn't coming down so hard it's causing crusting or washing on your specific plot; use a seed dressed with fungicide if you can, since warm wet soil also favors seedling rots and bean fly; and avoid planting in a visible waterlogged depression even if the rest of the field is fine.

One thing that would sharpen this advice: is your plot on a slope, flat, or in a low-lying spot that collects water after heavy rain?

### 6. I grow groundnut in Senegal. Is the soil good for it?

*Type: coarse location + soil · Time: before 13.1 s, now 12.5 s*

*Tools called before: none*  
*Tools called now: none*

Groundnut in Senegal is almost entirely grown in the sandy "groundnut basin" — Kaolack, Kaffrine, Fatick, Diourbel and parts of Thiès. Those soils are deep, sandy, well-drained and naturally suited to groundnut, which actually prefers light, loose, non-waterlogging soil so the pods can develop easily and lifting at harvest is easy. The main natural limits there are low organic matter, low natural fertility (especially phosphorus and sometimes calcium for pod filling), and in places a slightly acid pH — all manageable with modest fertilizer or rock phosphate/gypsum at sowing, which is already common local practice.

If your field is in that sandy basin, the soil is generally good for groundnut and you don't need to change much beyond normal liming/fertilizer practice. If you are instead on heavier clay soil near a river valley (parts of the Senegal River valley or southern Senegal toward Kolda/Sédhiou), drainage and crusting can be a real problem for pod development and digging, and groundnut is less ideal there without ridging.

Could you tell me the town or district where your field is? With that I can pull the actual soil texture, pH and nutrient data for your spot and give you a precise answer instead of the regional picture.

### 7. How much rain fell in the middle of June on my farm?

*Type: past date · Time: before 18.0 s, now 12.4 s*

*Tools called before: get_historical_weather*  
*Tools called now: get_historical_weather*

From 10 to 20 June on your Kitale farm, almost no rain fell — just under 2 mm in total for the whole eleven days, with only a few light sprinkles on the 16th, 17th, 19th and 20th. That is far below what that period normally gets (around 72 mm), making it the driest stretch on record for those dates going back to 1991 — even drier than any of the past 30 years. It was also a bit warmer than usual at the same time.

If you were relying on that rain for germination, topdressing, or moisture for a crop planted around then, it's worth checking your field for drought stress or delayed emergence from that gap, since the ground would have dried out quickly with little rain and above-normal warmth. Let me know if you'd like me to check how the rest of June or early July turned out, or what the soil moisture looked like on your farm at that time.

### 8. Was this year's long rains season on my farm drier than normal?

*Type: past season vs normal · Time: before 13.2 s, now 12.6 s*

*Tools called before: get_historical_weather*  
*Tools called now: get_historical_weather*

No, this year's long rains (March–May) on your farm were not drier than normal — they were actually a bit above average. Your farm got about 575 mm over those three months, compared with the usual 500 mm or so for that period, which is roughly 14% more rain than normal. Out of the last 30 years, 22 of them had less rain than this year did in that season, so this was a comfortably wet long-rains season, not a dry one.

Temperatures during the season were also right at the usual level, so there was no extra heat stress adding to crop water demand. If you were worried about a dry run affecting a particular crop or field this past season — say waterlogging risk, delayed planting, or a dry spell within the season — let me know and I can look at the week-by-week pattern rather than just the season total.

### 9. What is the price of a bag of maize in Kenya right now?

*Type: web: prices · Time: before 30.2 s, now 15.8 s*

*Tools called before: web_search, web_search, web_search*  
*Tools called now: web_search*

Right now in Kenya a 90kg bag of maize is fetching roughly KES 4,000–4,500, depending on the market and grade. The official NCPB buying price being reported this week is about KES 4,000 a bag, while traders in places like Kitale/Trans Nzoia and other markets report open-market prices running a bit higher, around KES 4,300–4,500, since supplies have tightened and the country has had a notable maize shortfall this year.

A few things worth knowing: prices vary by county and by whether you're selling to NCPB, a broker, or a local miller, so your actual farm-gate price could be somewhat below the retail/open-market figure quoted above. Prices have also been climbing compared to a few months back, so if you're not under pressure to sell immediately, it may be worth checking with your local NCPB depot or a nearby miller before committing, since the gap between NCPB and open-market prices can be several hundred shillings per bag.

If you tell me which county or market you're selling into, I can help you think through timing (sell now vs. hold) based on where local prices and the season's supply outlook seem to be heading.

### 10. Is fall armyworm a problem for maize farmers in Kenya this season?

*Type: web: pest outbreak · Time: before 26.0 s, now 29.8 s*

*Tools called before: web_search, web_search, get_weather_forecast*  
*Tools called now: get_weather_forecast, get_historical_weather, web_search*

Yes — fall armyworm is a real and current concern for Kenyan maize growers this season, not just a theoretical risk. FAO reported recently that the pest is now present in more than 40 percent of Kenya's maize-growing areas and is still spreading, with infested fields losing up to 30 percent of their crop where it isn't controlled. Trans Nzoia (where Kitale sits) is one of the country's main maize belts, so this is directly relevant to your area.

The weather right now adds to the risk: Kitale is getting scattered rain with warm days (around 27–29°C) and mild nights over the next ten days — exactly the humid, warm conditions that let armyworm moths and caterpillars build up fast, especially on young, newly emerged or whorl-stage maize.

What this means for your field: don't wait for obvious damage before acting. Walk your maize at least twice a week, especially in the next two to three weeks if you have young plants, and check the whorl and base of leaves for the ragged "window-pane" feeding holes or frass (caterpillar droppings) that signal early attack. If you find caterpillars in more than about 1 in 5 plants, that's generally the point to treat — seed extension officers in the region recommend early-stage control with recommended insecticides (apply into the whorl where larvae hide) or, if you're set up for biological options, products based on Bt or NPV that are less harsh on natural enemies. Catching it early, before larvae burrow deep into the whorl, matters a lot — once they're large and hidden, sprays work far less well.

A couple of quick questions that would sharpen this advice: what stage is your maize at right now (just emerged, knee-high, tasseling), and have you already seen any leaf damage or caterpillars? That will tell me whether you need to act this week or just keep scouting.

### 11. Is there a government fertilizer subsidy I can get for my maize in Kenya?

*Type: web: programs · Time: before 25.0 s, now 14.8 s*

*Tools called before: web_search, web_search, web_search, web_search*  
*Tools called now: web_search*

Yes, Kenya still has the government fertilizer subsidy program, and as a maize farmer around Kitale/Trans Nzoia you should be able to use it, though supply has been tight lately.

How it works: the government imports fertilizer and sells it through NCPB depots (your nearest is the Kitale/Eldoret depot) at about half the normal shop price. Approved prices are roughly 3,500 shillings for a 50kg bag of DAP or urea, 2,875 for CAN, and similar rates for NPK blends. You pay cash on the spot; no credit is given, and you can't buy unlimited amounts at once — there's a per-farmer quota tied to your registered acreage.

To get it: register as a farmer through the eCitizen platform or at your local chief's/agriculture office, giving your national ID, KRA PIN, and proof of land (title, lease, or a letting agreement). Once approved you're added to the government's farmer input register and get an SMS when fertilizer is available at your depot, then you collect it in person with your ID.

One important caution for this season: North Rift farmers (including Trans Nzoia) have been reporting that subsidized CAN and other top-dressing fertilizer is often out of stock at NCPB depots right now, forcing people to buy from private agrovets at nearly double the price. So don't delay registering, and check with your local NCPB depot or chief's office on current stock before counting on subsidized fertilizer being there when you need it for top-dressing.

Do you already have your land documents and ID ready, or do you need help on what counts as acceptable proof of land if you're renting the plot?

### 12. Which maize varieties are recommended for my area?

*Type: web: varieties · Time: before 24.8 s, now 26.8 s*

*Tools called before: web_search, web_search*  
*Tools called now: web_search*

For Kitale's highland conditions (about 1,900 m, with reliable long rains), the maize hybrids that do best and are widely grown locally are from the Kenya Seed H6 series — H614, H616, H617, H628 and H629 — all bred for this zone, standing well and giving good yields over a 150–180 day season. Alongside these, Bayer/Dekalb hybrids DK8031 and DK9089, and SC Duma 43 from Seed Co, are common choices among Trans-Nzoia farmers and have decent resistance to grey leaf spot and rust, which are the main leaf diseases here. If you want a slightly shorter season (useful if planting is delayed or you want to reduce risk), DK777 or H6213 mature a bit earlier while still suited to this altitude.

A few things matter more than the variety name itself: always buy certified seed from a registered agrovet, since counterfeit seed is common, and choose a hybrid your local agrovet or KALRO Kitale office confirms is currently well-stocked and disease-tested for this season, since recommended lists are updated yearly. If your field has had grey leaf spot or ear rot problems before, mention that and I can narrow the choice to the more resistant hybrids. Is this for the coming long-rains planting, or are you deciding now for a different season?

### 13. Prices of beans are good now. Should I plant beans this week?

*Type: web + weather · Time: before 68.4 s, now 56.2 s*

*Tools called before: get_weather_forecast, get_seasonal_forecast, get_historical_weather, web_search*  
*Tools called now: get_weather_forecast, get_historical_weather, get_seasonal_forecast, get_soil_profile, web_search*

Good prices are tempting, but early December is not the usual bean-planting window for Kitale/Trans Nzoia. Your main bean season there is the long rains, with planting normally from late February into March; the short-rains bean crop is planted around July–August and harvested by now, in December. December through February is normally the dry stretch of the year here.

The good news: this year looks a bit wetter than that dry season usually is. Rain is forecast on and off over the next two weeks (several showers, soil already holding decent moisture in the topsoil), and the outlook for December–February points to above-normal rain for the region. But "above normal" for this period still only adds up to roughly 60mm in December, 40mm in January and 60mm in February — modest totals, nothing like a full rainy season. A bean crop typically needs 300–400mm spread fairly evenly over its 60–90 day cycle, with no long dry gap especially at flowering and pod-fill. The current outlook doesn't guarantee that.

So planting a full-season bean variety now carries real risk of a dry spell hitting it mid-cycle. If you still want to try to catch these prices, the safer route is a short-duration, drought-tolerant variety such as KAT B1 or KAT B9 (60–75 days to maturity) — it can get in and out before any dry spell bites, using the moisture that's there now plus the next week or so of rain. A full-season variety is better held back for the February–March planting, when the long rains are reliable.

Do you have any irrigation or water source for backup, or would this planting be entirely rain-fed?
