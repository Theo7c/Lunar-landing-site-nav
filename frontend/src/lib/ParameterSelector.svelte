<script>
    import { LANDER_PRESETS } from "../shared/lander.js";
    import { LANDING_SITES_PRESETS } from "../shared/landing_sites.js";
    import { addSite } from "../shared/sites.svelte.js";
    import { inputs } from "../shared/inputs.svelte.js";
    import { API_URL } from "../shared/config.svelte.js";
    import { config } from "../shared/config.svelte.js";

    const allSitePresets = LANDING_SITES_PRESETS.flatMap(g => g.sites);

    function resolveSiteName(lat, lon, siteId) {
        const match = allSitePresets.find(
            s => Math.abs(s.lat - Number(lat)) < 0.02 && Math.abs(s.lng - Number(lon)) < 0.02
        );
        return match?.name ?? (siteId ? String(siteId) : "");
    }

    function getSafeRoverDist() {
        const n = Number(inputs.roverDist);
        if (inputs.roverDist === null || inputs.roverDist === "" || !Number.isFinite(n)) return 10;
        return Math.min(100, Math.max(0, n));
    }

    let searching = $state(false);
    let asking = $state(false);

    // update lander parameters based on selection
    function onLanderChange(e) {
        const preset = LANDER_PRESETS.find(l => l.id === e.currentTarget.value);
        if (preset) inputs.lander = { ...preset };   // copy so the preset constants are never mutated
    }

    // gemini weight helper
    const justification = $state({
        "msg": ""
    });

    // adds best 5 sites for mission parameters
    async function onAllSiteSearch() {
        if (searching) return;
        searching = true;
        try {
            const rawSafety = Math.max(0, Number(inputs.safety) || 0);
            const rawScience = Math.max(0, Number(inputs.science) || 0);
            const rawSun = Math.max(0, Number(inputs.sun) || 0);
            const rawEarth = Math.max(0, Number(inputs.earth) || 0);
            const weightSum = rawSafety + rawScience + rawSun + rawEarth;

            const params = new URLSearchParams({
                "w_safety": weightSum > 0 ? rawSafety : 0.25,
                "w_science": weightSum > 0 ? rawScience : 0.25,
                "w_sun": weightSum > 0 ? rawSun : 0.25,
                "w_earth": weightSum > 0 ? rawEarth : 0.25,
                "time_start": config.timeStart,
                "time_end": config.timeEnd,
                "r_max_km": getSafeRoverDist(),
                "return_to_lander": !!inputs.return,
                "max_slope_limit_deg": inputs.lander?.max_slope_limit_deg ?? 15.0,
                "mean_slope_limit_deg": inputs.lander?.mean_slope_limit_deg ?? 10.0,
                "roughness_limit_m": inputs.lander?.roughness_limit_m ?? 25.0,
            });

            const res = await fetch(`${API_URL}api/sites/scores?${params}`);
            if (!res.ok) throw new Error(`API error ${res.status}`);

            const raw = await res.json();

            for (let i = 0; i < raw.top_sites.length; i++) {
                const candidate = raw.top_sites[i];
                const name = resolveSiteName(candidate.lat, candidate.lon, candidate.site_id);
                await addSite(candidate.lat, candidate.lon, name); // TODO: implement more efficiency
            }
        } catch (e) {
            console.error("Failed to search all sites", e);
            justification.msg = "Site search failed. Please verify the mission window and try again.";
        } finally {
            searching = false;
        }
    }

    // ask gemini
    async function onAsk() {
        if (asking) return;
        const prompt = (inputs.geminiPrompt || "").trim();
        if (!prompt) {
            justification.msg = "Enter a mission description before clicking Ask.";
            return;
        }
        asking = true;
        try {
            // query API for data for a specific site
            const params = new URLSearchParams({
                "query": prompt
            });

            const res = await fetch(`${API_URL}api/ai?${params}`);
            if (!res.ok) throw new Error(`API error ${res.status}`);

            const raw = await res.json();
            inputs.safety = raw.weights[0];
            inputs.science = raw.weights[1];
            inputs.sun = raw.weights[2];
            inputs.earth = raw.weights[3];

            // update justification
            justification["msg"] = raw.justifications;

            // update with suggested latitude and longitude
            inputs.lat = raw.coords[0];
            inputs.lng = raw.coords[1];
        } catch (e) {
            console.error("Failed to query AI assistant", e);
            justification.msg = "AI request failed. Please try again in a moment.";
        } finally {
            asking = false;
        }
    }
</script>

<div class="site-selector__wrapper">
    <div class="site-selector__container" style="height: 50vh">

        <!-- capabilities -->
        <h4 class="site-selector__input__header">Capabilities</h4>
        <div class="site-selector__row">
            <div class="site-selector__input">
                <p class="site-selector__input__label">Rover Distance (km)</p>
                <input
                        class="site-selector__input__input"
                        type="number"
                        id="roverdist"
                        name="Rover Distance (km)"
                        bind:value={inputs.roverDist}
                        min="1"
                        max="50"
                        step="1"
                />
            </div>
            <div class="site-selector__input">
                <p class="site-selector__input__label">Return</p>
                <input
                        class="site-selector__input__input"
                        type="checkbox"
                        id="return"
                        name="Return"
                        bind:checked={inputs.return}
                />
            </div>
            <div class="site-selector__input">
                <p class="site-selector__input__label">Lander</p>
                <select
                        name="Lander"
                        id="lander"
                        class="site-selector__input__input"
                        value={inputs.lander?.id}
                        onchange={onLanderChange}
                >
                    {#each LANDER_PRESETS as l}
                        <option value={l.id}>{l.label}</option>
                    {/each}
                </select>
            </div>
        </div>

        <!-- weights -->
        <h4 class="site-selector__input__header">Weights</h4>
        <div class="site-selector__row">
            <div class="site-selector__input">
                <p class="site-selector__input__label">Safety</p>
                <input
                        class="site-selector__input__input"
                        type="range"
                        id="safety"
                        name="Safety"
                        bind:value={inputs.safety}
                        min="0"
                        max="1"
                        step="0.05"
                />
            </div>
            <div class="site-selector__input">
                <p class="site-selector__input__label">Solar Power</p>
                <input
                        class="site-selector__input__input"
                        type="range"
                        id="sun"
                        name="Solar Power"
                        bind:value={inputs.sun}
                        min="0"
                        max="1"
                        step="0.05"
                />
            </div>
        </div>
        <div class="site-selector__row">
            <div class="site-selector__input">
                <p class="site-selector__input__label">Direct Earth Contact</p>
                <input
                        class="site-selector__input__input"
                        type="range"
                        id="earth"
                        name="Direct Earth Contact"
                        bind:value={inputs.earth}
                        min="0"
                        max="1"
                        step="0.05"
                />
            </div>
            <div class="site-selector__input">
                <p class="site-selector__input__label">Scientific Interest</p>
                <input
                        class="site-selector__input__input"
                        type="range"
                        id="science"
                        name="Scientific Interest"
                        bind:value={inputs.science}
                        min="0"
                        max="1"
                        step="0.05"
                />
            </div>
        </div>
        <button id="search-all-sites" class="site-selector__input__input site-selector__button" type="button" disabled={searching} onclick={onAllSiteSearch}>
            {searching ? "Searching..." : "Search All Sites"}
        </button>
        <!-- gemini ask inputs -->
        <div class="site-selector__row">
            <div class="site-selector__input" style="width: 92%; max-width: 44vw;">
                <input
                        class="site-selector__input__input"
                        style="flex: 1; min-width: 0;"
                        type="text"
                        id="geminiPrompt"
                        name="Gemini Prompt"
                        bind:value={inputs.geminiPrompt}
                        placeholder="Input mission information to generate weights."
                />
                <button id="ask-gemini" class="site-selector__input__input site-selector__button" type="button" disabled={asking} onclick={onAsk}>
                    {asking ? "Asking..." : "Ask"}
                </button>
            </div>
        </div>
        <p class="site-selector__justification">{justification["msg"]}</p>
    </div>
</div>
