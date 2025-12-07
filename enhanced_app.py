    # app.py
    # BioSprout Hub - Enhanced Agent-Based Simulator (Streamlit)
    # Constructed by: Terkuma Saaondo for BioSprout Hub (biosprouthub@gmail.com)
    # Features: enhanced UI, dashboard, multi-species ecosystem, evolution & genetics,
    # downloadable python version, CSV export, presets, and Streamlit-ready.

    import streamlit as st
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import random
    import io
    import time
    from matplotlib import colors

    st.set_page_config(page_title='BioSprout Hub — Agent Ecosystem', layout='wide', initial_sidebar_state='expanded')
    st.title('🌱 BioSprout Hub — Agent Ecosystem Simulator')
    st.markdown('**Constructed by:** Terkuma Saaondo  &nbsp;&nbsp;|&nbsp;&nbsp; **Contact:** biosprouthub@gmail.com')
    st.markdown('---')

    # ---------------- Sidebar: Controls ----------------
    with st.sidebar:
        st.header('Simulation Controls')
        preset = st.selectbox('Choose a preset', ['Custom', 'Real-world: Urban Park', 'Island Restoration', 'Invasive Spread', 'Research: Evolution Test'])

        # grid & runtime
        GRID_SIZE = st.slider('Grid size (cells per side)', 20, 120, 50)
        STEPS = st.number_input('Max steps', min_value=10, max_value=5000, value=500, step=10)

        # species settings
        n_species = st.selectbox('Species count', [1, 2, 3], index=1)
        species_defaults = []
        for s in range(int(n_species)):
            st.markdown(f'**Species {s+1} settings**')
            name = st.text_input(f'Species {s+1} name', value=f'Species_{s+1}', key=f'name_{s}')
            n_agents = st.slider(f'Initial agents (species {s+1})', 1, 500, 40, key=f'n_{s}')
            start_energy = st.slider(f'Initial energy (species {s+1})', 1, 200, 60, key=f'e_{s}')
            foraging_trait = st.slider(f'Foraging trait (0-1) (species {s+1})', 0.0, 1.0, 0.5, key=f't_{s}')
            species_defaults.append({'name': name, 'n': n_agents, 'energy': start_energy, 'trait': foraging_trait})
            st.markdown('---')

        # ecology parameters
        PATCHY = st.checkbox('Use patchy habitat (heterogeneity)', value=True)
        if PATCHY:
            PATCH_COVERAGE = st.slider('Patch coverage (fraction)', 0.0, 0.6, 0.12)
            PATCH_RICHNESS = st.slider('Patch richness multiplier', 1.0, 3.0, 1.8)
        else:
            PATCH_COVERAGE = 0.0
            PATCH_RICHNESS = 1.0

        SEED_INTAKE_PROB = st.slider('Seed pickup probability', 0.0, 1.0, 0.08)
        SEED_DROP_PROB = st.slider('Seed drop probability', 0.0, 1.0, 0.15)
        GERMINATION_BASE = st.slider('Base germination probability', 0.0, 1.0, 0.18)
        PLANT_SEED_PRODUCTION = st.slider('Per-plant seed production (per step)', 0.0, 0.05, 0.003)
        MAX_PLANTS_PER_CELL = st.slider('Max plants per cell (carrying capacity)', 1, 10, 3)
        MUTATION_RATE = st.slider('Trait mutation magnitude (std)', 0.0, 0.2, 0.03)
        REPRODUCTION_ENERGY = st.slider('Reproduction energy threshold', 1.0, 40.0, 12.0)

        st.markdown('---')
        st.subheader('Playback & Controls')
        run_button = st.button('▶️ Run')
        pause_button = st.button('⏸ Pause')
        step_button = st.button('⏭ Step once')
        reset_button = st.button('🔁 Reset')
        autoplay = st.checkbox('Auto-play', value=True)
        speed = st.slider('Playback speed (seconds per step)', 0.0, 1.5, 0.06)
        export_csv = st.button('💾 Export CSV of last run')
        st.markdown('---')
        st.markdown('**Presets**: choose a scenario to prime parameter choices before running.')
        st.caption('Real-world: Urban Park preset replicates patchy green spaces and many dispersers.')

    # Apply simple preset adjustments to make life easier (only when preset selected)
    if preset == 'Real-world: Urban Park':
        GRID_SIZE = max(GRID_SIZE, 60)
        SEED_INTAKE_PROB = max(SEED_INTAKE_PROB, 0.10)
        SEED_DROP_PROB = max(SEED_DROP_PROB, 0.18)
        GERMINATION_BASE = max(GERMINATION_BASE, 0.20)
        PATCH_COVERAGE = max(PATCH_COVERAGE, 0.12)
    elif preset == 'Island Restoration':
        GRID_SIZE = max(GRID_SIZE, 50)
        GERMINATION_BASE = max(GERMINATION_BASE, 0.25)
        PLANT_SEED_PRODUCTION = max(PLANT_SEED_PRODUCTION, 0.004)
    elif preset == 'Invasive Spread':
        GERMINATION_BASE = max(GERMINATION_BASE, 0.3)
        SEED_INTAKE_PROB = max(SEED_INTAKE_PROB, 0.12)
        PLANT_SEED_PRODUCTION = max(PLANT_SEED_PRODUCTION, 0.01)
    elif preset == 'Research: Evolution Test':
        MUTATION_RATE = max(MUTATION_RATE, 0.05)
        REPRODUCTION_ENERGY = max(REPRODUCTION_ENERGY, 8.0)

    # ---------------- Model classes ----------------
    class Disperser:
        def __init__(self, id, species_idx, x, y, trait=0.5, energy=8.0):
            self.id = id
            self.species = species_idx
            self.x = int(x); self.y = int(y)
            self.trait = float(trait)  # e.g., dispersal tendency / foraging efficiency
            self.energy = float(energy)
            self.carrying_seed = 0
        def move(self, grid_size):
            # Movement influenced by trait: higher trait -> wider steps and slightly higher energy cost
            step_mean = max(1, int(round(self.trait * 3)))
            dx = random.randint(-step_mean, step_mean)
            dy = random.randint(-step_mean, step_mean)
            self.x = (self.x + dx) % grid_size
            self.y = (self.y + dy) % grid_size
            # cost proportional to distance moved
            self.energy -= 0.15 + 0.05 * (abs(dx) + abs(dy))
            return f"Agent {self.id} (S{self.species+1}) moved ({dx},{dy}) -> ({self.x},{self.y}); energy={self.energy:.2f}"
        def maybe_pick_seed(self, plants_grid):
            if plants_grid[self.x, self.y] > 0 and self.carrying_seed == 0:
                if random.random() < SEED_INTAKE_PROB:
                    self.carrying_seed = 1
                    return f"Agent {self.id} (S{self.species+1}) picked up seed at ({self.x},{self.y})"
            return None
        def maybe_drop_seed(self, seed_bank):
            if self.carrying_seed == 1 and random.random() < SEED_DROP_PROB:
                seed_bank[self.x, self.y] += 1
                self.carrying_seed = 0
                return f"Agent {self.id} (S{self.species+1}) dropped seed at ({self.x},{self.y})"
            return None
        def try_reproduce(self, agents_list, next_id):
            if self.energy >= REPRODUCTION_ENERGY:
                child_trait = self.trait + random.gauss(0, MUTATION_RATE)
                child_trait = min(max(child_trait, 0.0), 1.0)
                self.energy /= 2.0
                baby = Disperser(next_id, self.species, self.x, self.y, trait=child_trait, energy=self.energy)
                agents_list.append(baby)
                return next_id + 1, f"Agent {self.id} (S{self.species+1}) reproduced -> Agent {next_id} (trait={child_trait:.3f})"
            return next_id, None
        def is_dead(self):
            return self.energy <= 0.0

    # ---------------- State & Initialization ----------------
    if 'sim_state' not in st.session_state or reset_button:
        st.session_state['sim_state'] = {}
        s = st.session_state['sim_state']
        s['step'] = 0; s['history'] = []; s['running'] = False; s['agents'] = []; s['seed_bank'] = None; s['plants'] = None; s['habitat'] = None; s['next_id'] = 1

    s = st.session_state['sim_state']

    def initialize():
        grid_shape = (GRID_SIZE, GRID_SIZE)
        plants = np.zeros(grid_shape, dtype=int)
        seed_bank = np.zeros(grid_shape, dtype=int)
        habitat = np.ones(grid_shape, dtype=float)
        # patchy habitat
        if PATCHY and PATCH_COVERAGE > 0:
            n_patch_cells = int(GRID_SIZE*GRID_SIZE*PATCH_COVERAGE)
            for _ in range(n_patch_cells):
                x = random.randrange(GRID_SIZE); y = random.randrange(GRID_SIZE)
                habitat[x,y] = PATCH_RICHNESS
        # initial plants randomly placed
        placed = 0; attempts = 0; max_attempts = max(1000, INITIAL_PLANTS*20 if 'INITIAL_PLANTS' in globals() else 2000)
        initial_plants = min(int(GRID_SIZE*GRID_SIZE*0.2), 200)  # modest default if not provided
        while placed < initial_plants and attempts < max_attempts:
            x = random.randrange(GRID_SIZE); y = random.randrange(GRID_SIZE)
            plants[x,y] += 1; placed += 1; attempts += 1
        # initialize agents per species
        agents = []; next_id = 1
        for si, spec in enumerate(species_defaults):
            for _ in range(int(spec['n'])):
                x = random.randrange(GRID_SIZE); y = random.randrange(GRID_SIZE)
                trait = spec['trait'] + random.uniform(-0.05, 0.05)
                trait = min(max(trait, 0.0), 1.0)
                energy = float(max(4.0, min(120.0, spec['energy'] + random.uniform(-10,10))))
                agents.append(Disperser(next_id, si, x, y, trait=trait, energy=energy))
                next_id += 1
        s['agents'] = agents; s['seed_bank'] = seed_bank; s['plants'] = plants; s['habitat'] = habitat; s['next_id'] = next_id; s['step'] = 0; s['history'] = []; s['running'] = False

    # initialize on first run or reset
    if reset_button or s['plants'] is None:
        initialize()

    # ---------------- UI Layout: Main ----------------
    tabs = st.tabs(['Simulation', 'Dashboard', 'Settings & Export', 'About'])

    sim_tab = tabs[0]
    dash_tab = tabs[1]
    set_tab = tabs[2]
    about_tab = tabs[3]

    with sim_tab:
        st.subheader('Simulation View — Live')
        col1, col2 = st.columns([2,1])
        with col1:
            plot_area = st.empty()
        with col2:
            st.markdown('**Controls**')
            st.write(f"Step: {s['step']}") 
            st.write(f"Agents: {len(s['agents'])}") 
            st.write(f"Total plants: {int(s['plants'].sum())}") 
            logfile = st.empty()

    # ---------------- Core simulation step function ----------------
    def sim_step():
        agents = s['agents']; plants = s['plants']; seed_bank = s['seed_bank']; habitat = s['habitat']
        events = []
        # plants produce seeds
        produced_chance = np.random.random(size=(GRID_SIZE, GRID_SIZE)) < PLANT_SEED_PRODUCTION
        seed_bank += (produced_chance.astype(int) * plants)
        # shuffle agents
        random.shuffle(agents)
        newborns = []
        for agent in agents:
            events.append(agent.move(GRID_SIZE))
            pick = agent.maybe_pick_seed(plants); 
            if pick: events.append(pick)
            drop = agent.maybe_drop_seed(seed_bank)
            if drop: events.append(drop)
            s['next_id'], repro_msg = agent.try_reproduce(newborns, s['next_id'])
            if repro_msg: events.append(repro_msg)
        # remove dead agents
        alive = [a for a in agents if not a.is_dead()]
        deaths = len(agents) - len(alive)
        if deaths>0: events.append(f"{deaths} agents died this step") 
        agents = alive
        # add newborns
        agents.extend(newborns)
        # germinate seeds (stochastic)
        germ_prob = np.clip(GERMINATION_BASE * habitat, 0.0, 1.0)
        xs, ys = np.nonzero(seed_bank)
        for x,y in zip(xs, ys):
            s_count = seed_bank[x,y]
            if s_count<=0: continue
            slots = MAX_PLANTS_PER_CELL - plants[x,y]
            if slots<=0: continue
            germs = np.random.binomial(s_count, germ_prob[x,y])
            established = min(germs, slots)
            if established>0:
                plants[x,y] += established
                seed_bank[x,y] = max(0, seed_bank[x,y] - established)
                events.append(f"{established} seeds germinated at ({x},{y})")
        # seed decay
        decay_mask = np.random.random(size=(GRID_SIZE, GRID_SIZE)) < 0.002
        seed_bank[decay_mask] = np.maximum(0, seed_bank[decay_mask]-1)
        # update state and history
        s['agents'] = agents; s['plants'] = plants; s['seed_bank'] = seed_bank
        s['step'] += 1
        # record summary stats
        pop_by_species = {}
        mean_trait_by_species = {}
        for si in range(int(n_species)):
            members = [a for a in agents if a.species==si]
            pop_by_species[f'species_{si+1}_pop'] = len(members)
            mean_trait_by_species[f'species_{si+1}_mean_trait'] = np.mean([m.trait for m in members]) if len(members)>0 else 0.0
        hist_point = {'step': s['step'], 'n_agents': len(agents), 'total_plants': int(plants.sum()), 'total_seeds': int(seed_bank.sum()), **pop_by_species, **mean_trait_by_species}
        s['history'].append(hist_point)
        return events

    # ---------------- Run loop & visualization ----------------
    if run_button:
        s['running'] = True
    if pause_button:
        s['running'] = False
    if step_button:
        s['running'] = False
        events = sim_step()
    # while loop for autoplay; use an upper bound to avoid blocking indefinitely in Streamlit
    if s['running'] and autoplay:
        for _ in range(1):  # step once per rerun cycle to allow Streamlit responsiveness
            if s['step'] >= STEPS or len(s['agents'])==0:
                s['running'] = False
                break
            events = sim_step()
            # visualize in plot_area
            agents = s['agents']; plants = s['plants']
            fig, ax = plt.subplots(figsize=(6,6))
            cmap = plt.cm.YlGn; norm = colors.Normalize(vmin=0, vmax=max(3, plants.max()))
            ax.imshow(plants.T, origin='lower', cmap=cmap, norm=norm)
            xs = [a.x for a in agents]; ys = [a.y for a in agents]
            ax.scatter(xs, ys, c=[a.species for a in agents], s=10, cmap='tab10', alpha=0.8)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"Step {s['step']} — Agents: {len(agents)} — Plants: {int(plants.sum())}")
            plot_area.pyplot(fig)
            # update small log preview
            log_preview = "\n".join(events[-20:]) if len(events)>0 else 'No major events this step.'
            logfile.text(log_preview)
            time.sleep(max(0.0, speed))
            st.experimental_rerun()
    else:
        # static display of current state
        agents = s['agents']; plants = s['plants']
        fig, ax = plt.subplots(figsize=(6,6))
        cmap = plt.cm.YlGn; norm = colors.Normalize(vmin=0, vmax=max(3, plants.max()))
        ax.imshow(plants.T, origin='lower', cmap=cmap, norm=norm)
        xs = [a.x for a in agents]; ys = [a.y for a in agents]
        ax.scatter(xs, ys, c=[a.species for a in agents], s=10, cmap='tab10', alpha=0.8)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"Step {s['step']} — Agents: {len(agents)} — Plants: {int(plants.sum())}")
        plot_area.pyplot(fig)
        logfile.text('Simulation paused. Use Run or Step once to continue.')

    # ---------------- Dashboard tab ----------------
    with dash_tab:
        st.subheader('Dashboard: population & trait dynamics')
        if len(s['history'])>0:
            df_hist = pd.DataFrame(s['history'])
            df_display = df_hist.set_index('step')
            # plot populations
            st.line_chart(df_display[[c for c in df_display.columns if 'pop' in c or c=='n_agents']])
            # plot mean traits
            trait_cols = [c for c in df_display.columns if 'mean_trait' in c]
            if len(trait_cols)>0:
                st.line_chart(df_display[trait_cols])
            with st.expander('Show history table'):
                st.dataframe(df_display.tail(200))
        else:
            st.info('No history yet. Run at least one step.')

    # ---------------- Settings & Export ----------------
    with set_tab:
        st.subheader('Export & Download')
        st.markdown('You can download the current `app.py`, `requirements.txt`, and a `README.md` for deployment or offline use.')
        # create downloadable files on the fly
        if st.button('Download app.py'):
            # generate content (this file) as text for download
            app_text = open(__file__).read() if '__file__' in globals() else 'Please download the files provided by the developer.'
            st.download_button('Download app.py file', data=app_text, file_name='app.py', mime='text/x-python')
        # requirements content
        reqs = '\n'.join([ 'streamlit', 'numpy', 'pandas', 'matplotlib' ])
        st.download_button('Download requirements.txt', data=reqs, file_name='requirements.txt', mime='text/plain')
        # README
        readme = """# BioSprout Hub - Agent Ecosystem Simulator

Constructed by Terkuma Saaondo for BioSprout Hub (biosprouthub@gmail.com)

This Streamlit app simulates a multi-species agent ecosystem with seed dispersal, plant germination, evolution (trait mutation), and ecological dynamics. Use the sidebar to change parameters and run the simulation. Export history as CSV from the Dashboard tab.

Deployment:
1. Create a GitHub repo and add `app.py` and `requirements.txt`.
2. Go to https://share.streamlit.io and deploy from your GitHub repo.

"""
        st.download_button('Download README.md', data=readme, file_name='README.md', mime='text/markdown')
        if export_csv and len(s['history'])>0:
            csv_buffer = io.StringIO(); pd.DataFrame(s['history']).to_csv(csv_buffer, index=False)
            st.download_button('Download simulation CSV', data=csv_buffer.getvalue(), file_name='biosprout_simulation_history.csv', mime='text/csv')

    # ---------------- About tab ----------------
    with about_tab:
        st.markdown('''
        ### About this simulator
        - Educational & research-friendly agent-based model.
        - Multi-species capable with genetic traits and mutation.
        - Designed for outreach and international demonstration of BioSprout Hub capabilities.
        - Contact: biosprouthub@gmail.com
        ''')
        st.caption('© BioSprout Hub — Built by Terkuma Saaondo')

    # end of app
