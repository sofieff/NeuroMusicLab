"""
EEG Motor Imagery Music Composer - Clean Transition Version
=========================================================
This version implements a clear separation between the building phase (layering sounds) and the DJ phase (effect control),
with seamless playback of all layered sounds throughout both phases.
"""

# Set matplotlib backend to non-GUI for server/web use
import matplotlib
matplotlib.use('Agg')  # Set backend BEFORE importing pyplot
import matplotlib.pyplot as plt
import os
import gradio as gr
import numpy as np
from typing import Dict
from sound_manager import SoundManager
from data_processor import EEGDataProcessor
from classifier import MotorImageryClassifier
from config import DEMO_DATA_PATHS, CONFIDENCE_THRESHOLD

# --- Initialization ---
app_state = {
    'is_running': False,
    'demo_data': None,
    'demo_labels': None,
    'composition_active': False,
    'auto_mode': False
}

sound_manager = SoundManager()
data_processor = EEGDataProcessor()
classifier = MotorImageryClassifier()

# Load demo data
existing_files = [f for f in DEMO_DATA_PATHS if os.path.exists(f)]
if existing_files:
    app_state['demo_data'], app_state['demo_labels'] = data_processor.process_files(existing_files)
else:
    app_state['demo_data'], app_state['demo_labels'] = None, None

if app_state['demo_data'] is not None:
    classifier.load_model(n_chans=app_state['demo_data'].shape[1], n_times=app_state['demo_data'].shape[2])

# --- Helper Functions ---
def get_movement_sounds() -> Dict[str, str]:
    """Get the current sound files for each movement."""
    sounds = {}
    from sound_manager import AudioEffectsProcessor
    import tempfile
    import soundfile as sf
    # If in DJ mode, use effect-processed file if effect is ON
    dj_mode = getattr(sound_manager, 'current_phase', None) == 'dj_effects'
    for movement, sound_file in sound_manager.current_sound_mapping.items():
        if movement in ['left_hand', 'right_hand', 'left_leg', 'right_leg']:
            if sound_file is not None:
                sound_path = sound_manager.sound_dir / sound_file
                if sound_path.exists():
                    if dj_mode and sound_manager.active_effects.get(movement, False):
                        # Load audio, apply effect, save to temp file
                        data, sr = sf.read(str(sound_path))
                        if len(data.shape) > 1:
                            data = np.mean(data, axis=1)
                        processed = AudioEffectsProcessor.process_layer_with_effects(
                            data, sr, movement, sound_manager.active_effects
                        )
                        # Save to temp file
                        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
                        sf.write(tmp.name, processed, sr)
                        print(f"DEBUG: Playing PROCESSED audio for {movement}: {tmp.name}")
                        sounds[movement] = tmp.name
                    else:
                        print(f"DEBUG: Playing ORIGINAL audio for {movement}: {sound_path.resolve()}")
                        sounds[movement] = str(sound_path.resolve())
    return sounds

def create_eeg_plot(eeg_data: np.ndarray, target_movement: str, predicted_name: str, confidence: float, sound_added: bool) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes = axes.flatten()
    time_points = np.arange(eeg_data.shape[1]) / 200
    channel_names = ['C3', 'C4']
    for i in range(min(2, eeg_data.shape[0])):
        color = 'green' if sound_added else 'blue'
        axes[i].plot(time_points, eeg_data[i], color=color, linewidth=1)
        axes[i].set_title(f'{channel_names[i] if i < len(channel_names) else f"Channel {i+1}"}')
        axes[i].set_xlabel('Time (s)')
        axes[i].set_ylabel('Amplitude (µV)')
        axes[i].grid(True, alpha=0.3)
    title = f"Target: {target_movement.replace('_', ' ').title()} | Predicted: {predicted_name.replace('_', ' ').title()} ({confidence:.2f})"
    fig.suptitle(title, fontsize=12, fontweight='bold')
    fig.tight_layout()
    plt.close(fig)
    return fig

def format_composition_summary(composition_info: Dict) -> str:
    if not composition_info.get('layers_by_cycle'):
        return "No composition layers yet"
    summary = []
    for cycle, layers in composition_info['layers_by_cycle'].items():
        summary.append(f"Cycle {cycle + 1}: {len(layers)} layers")
        for layer in layers:
            movement = layer.get('movement', 'unknown')
            confidence = layer.get('confidence', 0)
            summary.append(f"  • {movement.replace('_', ' ').title()} ({confidence:.2f})")
    # DJ Effects Status removed from status tab as requested
    return "\n".join(summary) if summary else "No composition layers"

# --- Main Logic ---
def start_composition():
    '''
    Start the composition process.
    '''
    global app_state
    if not app_state['composition_active']:
        app_state['composition_active'] = True
        sound_manager.start_new_cycle()
    print(f"DEBUG: [start_composition] current_phase={sound_manager.current_phase}, movements_completed={sound_manager.movements_completed}")
    if app_state['demo_data'] is None:
        return "❌ No data", "❌ No data", "❌ No data", None, None, None, None, None, None, "No EEG data available"
    # Force first trial to always be left_hand/instrumental
    if len(sound_manager.movements_completed) == 0:
        next_movement = 'left_hand'
        left_hand_label = [k for k, v in classifier.class_names.items() if v == 'left_hand'][0]
        import numpy as np
        matching_indices = np.where(app_state['demo_labels'] == left_hand_label)[0]
        chosen_idx = np.random.choice(matching_indices)
        epoch_data = app_state['demo_data'][chosen_idx]
        true_label = left_hand_label
        true_label_name = 'left_hand'
    else:
        epoch_data, true_label = data_processor.simulate_real_time_data(app_state['demo_data'], app_state['demo_labels'], mode="class_balanced")
        true_label_name = classifier.class_names[true_label]
        next_movement = sound_manager.get_current_target_movement()
    if next_movement == "cycle_complete":
        print("DEBUG: [start_composition] Transitioning to DJ mode!")
        return continue_dj_phase()
    predicted_class, confidence, probabilities = classifier.predict(epoch_data)
    predicted_name = classifier.class_names[predicted_class]
    print(f"TRIAL: true_label={true_label_name}, presented_target={next_movement}, predicted={predicted_name}")
    # Only add sound if confidence > threshold, predicted == true label, and true label matches the prompt
    if confidence > CONFIDENCE_THRESHOLD and predicted_name == true_label_name:
        result = sound_manager.process_classification(predicted_name, confidence, CONFIDENCE_THRESHOLD, force_add=True)
    else:
        result = {'sound_added': False}
    fig = create_eeg_plot(epoch_data, true_label_name, predicted_name, confidence, result['sound_added'])
    
    # Only play completed movement sounds (layered)
    sounds = get_movement_sounds()
    completed_movements = sound_manager.movements_completed

    # Assign audio paths only for completed movements
    left_hand_audio = sounds.get('left_hand') if 'left_hand' in completed_movements else None
    right_hand_audio = sounds.get('right_hand') if 'right_hand' in completed_movements else None
    left_leg_audio = sounds.get('left_leg') if 'left_leg' in completed_movements else None
    right_leg_audio = sounds.get('right_leg') if 'right_leg' in completed_movements else None

    print("DEBUG: movement sound paths:", sounds)
    print("DEBUG: completed movements:", completed_movements)
    print("DEBUG: left_hand_audio:", left_hand_audio, "exists:", os.path.exists(left_hand_audio) if left_hand_audio else None)
    print("DEBUG: right_hand_audio:", right_hand_audio, "exists:", os.path.exists(right_hand_audio) if right_hand_audio else None)
    print("DEBUG: left_leg_audio:", left_leg_audio, "exists:", os.path.exists(left_leg_audio) if left_leg_audio else None)
    print("DEBUG: right_leg_audio:", right_leg_audio, "exists:", os.path.exists(right_leg_audio) if right_leg_audio else None)
    



    # 2. Movement Commands: show mapping for all movements
    movement_emojis = {
        "left_hand": "👈",
        "right_hand": "👉",
        "left_leg": "🦵",
        "right_leg": "🦵",
    }
    movement_command_lines = []
    for movement in ["left_hand", "right_hand", "left_leg", "right_leg"]:
        sound_file = sound_manager.current_sound_mapping.get(movement, "")
        instrument_type = ""
        for key in ["bass", "drums", "instruments", "vocals"]:
            if key in sound_file.lower():
                instrument_type = key if key != "instruments" else "instrument"
                break
        pretty_movement = movement.replace("_", " ").title()
        pretty_instrument = instrument_type.capitalize() if instrument_type else "--"
        emoji = movement_emojis.get(movement, "")
        movement_command_lines.append(f"{emoji} {pretty_movement}: {pretty_instrument}")
    movement_command_text = "🎼 Composition Mode - Movement to Layers Mapping\n" + "\n".join(movement_command_lines)

    # 3. Next Trial: will be set dynamically in timer_tick
    next_trial_text = ""

    composition_info = sound_manager.get_composition_info()
    status_text = format_composition_summary(composition_info)
    return (
        movement_command_text,
        next_trial_text,
        fig,
        left_hand_audio,
        right_hand_audio,
        left_leg_audio,
        right_leg_audio,
        status_text
    )

def continue_dj_phase():
    global app_state
    print(f"DEBUG: [continue_dj_phase] Entered DJ mode. current_phase={sound_manager.current_phase}")
    if not app_state['composition_active']:
        return "❌ Not active", "❌ Not active", "❌ Not active", None, None, None, None, None, None, "Click 'Start Composing' first"
    if app_state['demo_data'] is None:
        return "❌ No data", "❌ No data", "❌ No data", None, None, None, None, None, None, "No EEG data available"
    # DJ phase: classify and apply effects, but always play all layered sounds
    epoch_data, true_label = data_processor.simulate_real_time_data(app_state['demo_data'], app_state['demo_labels'], mode="class_balanced")
    predicted_class, confidence, probabilities = classifier.predict(epoch_data)
    predicted_name = classifier.class_names[predicted_class]
    # Toggle effect if confidence is high
    if confidence > CONFIDENCE_THRESHOLD:
        print(f"DEBUG: [continue_dj_phase] Toggling DJ effect for movement: {predicted_name}")
        sound_manager.toggle_dj_effect(predicted_name, brief=True, duration=1.0)
    true_label_name = classifier.class_names[true_label]
    # Only turn plot green if effect is actually toggled (applied)
    effect_applied = False
    if confidence > CONFIDENCE_THRESHOLD:
        result = sound_manager.toggle_dj_effect(predicted_name, brief=True, duration=1.0)
        effect_applied = result.get("effect_applied", False)
    else:
        result = None
    fig = create_eeg_plot(epoch_data, true_label_name, predicted_name, confidence, effect_applied)
    # Always play all completed movement sounds (layered)
    sounds = get_movement_sounds()
    completed_movements = sound_manager.movements_completed
    left_hand_audio = sounds.get('left_hand') if 'left_hand' in completed_movements else None
    right_hand_audio = sounds.get('right_hand') if 'right_hand' in completed_movements else None
    left_leg_audio = sounds.get('left_leg') if 'left_leg' in completed_movements else None
    right_leg_audio = sounds.get('right_leg') if 'right_leg' in completed_movements else None
    # Show DJ effect mapping for each movement with ON/OFF status and correct instrument mapping
    movement_map = {
        "left_hand": {"effect": "Echo", "instrument": "Instrument"},
        "right_hand": {"effect": "Low Pass", "instrument": "Bass"},
        "left_leg": {"effect": "Compressor", "instrument": "Drums"},
        "right_leg": {"effect": "High Pass", "instrument": "Vocals"},
    }
    emoji_map = {"left_hand": "👈", "right_hand": "👉", "left_leg": "🦵", "right_leg": "🦵"}
    # Get effect ON/OFF status from sound_manager.active_effects
    movement_command_lines = []
    for m in ["left_hand", "right_hand", "left_leg", "right_leg"]:
        status = "ON" if sound_manager.active_effects.get(m, False) else "off"
        movement_command_lines.append(f"{emoji_map[m]} {m.replace('_', ' ').title()}: {movement_map[m]['effect']} [{status}] → {movement_map[m]['instrument']}")
    target_text = "🎧 DJ Mode - Movement to Effect Mapping\n" + "\n".join(movement_command_lines)
    # In DJ mode, Next Trial should only show the prompt, not the predicted/target movement
    predicted_text = "Imagine next movement"
    composition_info = sound_manager.get_composition_info()
    status_text = format_composition_summary(composition_info)
    # Ensure exactly 10 outputs: [textbox, textbox, plot, audio, audio, audio, audio, textbox, timer, button]
    # Use fig for the plot, and fill all outputs with correct types
    return (
        target_text,            # Movement Commands (textbox)
        predicted_text,         # Next Trial (textbox)
        fig,                    # EEG Plot (plot)
        left_hand_audio,        # Left Hand (audio)
        right_hand_audio,       # Right Hand (audio)
        left_leg_audio,         # Left Leg (audio)
        right_leg_audio,        # Right Leg (audio)
        status_text,            # Composition Status (textbox)
        gr.update(),            # Timer (update object)
        gr.update()             # Continue DJ Button (update object)
    )

# --- Gradio UI ---
def create_interface():
    with gr.Blocks(title="EEG Motor Imagery Music Composer", theme=gr.themes.Citrus()) as demo:
        with gr.Tabs():
            with gr.TabItem("Automatic Music Composition"):
                gr.Markdown("# 🧠🎵 EEG Motor Imagery Rehabilitation Composer")
                #gr.Markdown("**Therapeutic Brain-Computer Interface for Motor Recovery**\n\nCreate beautiful music compositions using your brain signals! This rehabilitation tool helps strengthen motor imagery skills while creating personalized musical pieces.")
                gr.Markdown("""
                **How the Task Works**

                This app has **two stages**:

                1. **Music Composition Stage**: Use your motor imagery (imagine moving your left hand, right hand, left leg, or right leg) to add musical layers. Each correct, high-confidence brain signal prediction adds a new sound to your composition. The system will prompt you with a movement to imagine, and you should focus on that movement until the next prompt.

                2. **DJ Effects Stage**: After all four movements are completed, you enter DJ mode. Here, you can apply effects and control playback of your own composition using new commands. The interface and available controls will change to let you experiment with your music.

                > **Note:** In DJ mode, each effect is only triggered every 4th time you perform the same movement. This prevents tracks from reloading too frequently.

                **Commands and controls will change between stages.** Follow the on-screen instructions for each phase.
                """)
                
                with gr.Row():
                    with gr.Column(scale=2):
                        start_btn = gr.Button("🎵 Start Composing", variant="primary", size="lg")
                        stop_btn = gr.Button("🛑 Stop", variant="stop", size="md")
                        continue_btn = gr.Button("⏭️ Continue DJ Phase", variant="primary", size="lg", visible=False)
                        timer = gr.Timer(value=1.0, active=False)  # 4 second intervals
                        predicted_display = gr.Textbox(label="🧠 Movement Commands", interactive=False, value="--", lines=4)
                        timer_display = gr.Textbox(label="⏱️ Next Trial", interactive=False, value="--")
                        eeg_plot = gr.Plot(label="EEG Data Visualization")
                    with gr.Column(scale=1):
                        left_hand_sound = gr.Audio(label="👈 Left Hand", interactive=False, autoplay=True, visible=True)
                        right_hand_sound = gr.Audio(label="👉 Right Hand", interactive=False, autoplay=True, visible=True)
                        left_leg_sound = gr.Audio(label="🦵 Left Leg", interactive=False, autoplay=True, visible=True)
                        right_leg_sound = gr.Audio(label="🦵 Right Leg", interactive=False, autoplay=True, visible=True)
                        composition_status = gr.Textbox(label="Composition Status", interactive=False, lines=5)

                def start_and_activate_timer():
                    result = start_composition()
                    last_trial_result[:] = result  # Initialize with first trial result
                    if "DJ Mode" not in result[0]:
                        return (*result, gr.update(active=True), gr.update(visible=False))
                    else:
                        return (*result, gr.update(active=False), gr.update(visible=True))
                
                # ITI logic: 3s blank, 1s prompt, then trial
                timer_counter = {"count": 0}
                last_trial_result = [None] * 9  # Adjust length to match your outputs
                def timer_tick():
                    # 0,1,2: blank, 3: prompt, 4: trial
                    if timer_counter["count"] < 3:
                        timer_counter["count"] += 1
                        # Show blank prompt, keep last outputs
                        if len(last_trial_result) == 8:
                            return (*last_trial_result, gr.update(active=True), gr.update(visible=False))
                        elif len(last_trial_result) == 10:
                            # DJ mode: blank prompt
                            result = list(last_trial_result)
                            result[1] = ""
                            return tuple(result)
                        else:
                            raise ValueError(f"Unexpected last_trial_result length: {len(last_trial_result)}")
                    elif timer_counter["count"] == 3:
                        timer_counter["count"] += 1
                        # Show prompt
                        result = list(last_trial_result)
                        result[1] = "Imagine next movement"
                        if len(result) == 8:
                            return (*result, gr.update(active=True), gr.update(visible=False))
                        elif len(result) == 10:
                            return tuple(result)
                        else:
                            raise ValueError(f"Unexpected result length in prompt: {len(result)}")
                    else:
                        timer_counter["count"] = 0
                        # Run trial
                        result = list(start_composition())
                        last_trial_result[:] = result  # Save for next blanks/prompts
                        if len(result) == 8:
                            # Pre-DJ mode: add timer and button updates
                            if any(isinstance(x, str) and "DJ Mode" in x for x in result):
                                print("DEBUG: [timer_tick] DJ mode detected in outputs, stopping timer and showing continue button.")
                                return (*result, gr.update(active=False), gr.update(visible=True))
                            else:
                                print("DEBUG: [timer_tick] Not in DJ mode, continuing trials.")
                                return (*result, gr.update(active=True), gr.update(visible=False))
                        elif len(result) == 10:
                            print("DEBUG: [timer_tick] Already in DJ mode, returning result as is.")
                            return tuple(result)
                        else:
                            raise ValueError(f"Unexpected result length in timer_tick: {len(result)}")
                
                def continue_dj():
                    result = continue_dj_phase()
                    if len(result) == 8:
                        return (*result, gr.update(active=False), gr.update(visible=True))
                    elif len(result) == 10:
                        return result
                    else:
                        raise ValueError(f"Unexpected result length in continue_dj: {len(result)}")
                start_btn.click(
                    fn=start_and_activate_timer,
                    outputs=[predicted_display, timer_display, eeg_plot,
                            left_hand_sound, right_hand_sound, left_leg_sound, right_leg_sound, composition_status, timer, continue_btn]
                )
                timer_event = timer.tick(
                    fn=timer_tick,
                    outputs=[predicted_display, timer_display, eeg_plot,
                            left_hand_sound, right_hand_sound, left_leg_sound, right_leg_sound, composition_status, timer, continue_btn]
                )
                def stop_composing():
                    timer_counter["count"] = 0
                    last_trial_result[:] = ["--"] * 9
                    app_state['composition_active'] = False  # Ensure new cycle on next start
                    # Clear UI and deactivate timer, hide continue button
                    return ("--", "Stopped", None, None, None, None, None, "Stopped", gr.update(active=False), gr.update(visible=False))

                stop_btn.click(
                    fn=stop_composing,
                    outputs=[predicted_display, timer_display, eeg_plot,
                            left_hand_sound, right_hand_sound, left_leg_sound, right_leg_sound, composition_status, timer, continue_btn],
                    cancels=[timer_event]
                )
                continue_btn.click(
                    fn=continue_dj,
                    outputs=[predicted_display, timer_display, eeg_plot,
                            left_hand_sound, right_hand_sound, left_leg_sound, right_leg_sound, composition_status, timer, continue_btn]
                )

            with gr.TabItem("Manual Classifier"):
                gr.Markdown("# 🧑‍💻 Manual Classifier Test")
                gr.Markdown("Select a movement and run the classifier manually on a random epoch for that movement. Results will be accumulated below.")
                movement_dropdown = gr.Dropdown(choices=["left_hand", "right_hand", "left_leg", "right_leg"], label="Select Movement")
                manual_btn = gr.Button("Run Classifier", variant="primary")
                manual_predicted = gr.Textbox(label="Predicted Class", interactive=False)
                manual_confidence = gr.Textbox(label="Confidence", interactive=False)
                manual_plot = gr.Plot(label="EEG Data Visualization")
                manual_probs = gr.Plot(label="Class Probabilities")
                manual_confmat = gr.Plot(label="Confusion Matrix (Session)")

                # Session state for confusion matrix
                from collections import defaultdict
                session_confmat = defaultdict(lambda: defaultdict(int))

                def manual_classify(selected_movement):
                    import matplotlib.pyplot as plt
                    import numpy as np
                    if app_state['demo_data'] is None or app_state['demo_labels'] is None:
                        return "No data", "No data", None, None, None
                    label_idx = [k for k, v in classifier.class_names.items() if v == selected_movement][0]
                    matching_indices = np.where(app_state['demo_labels'] == label_idx)[0]
                    if len(matching_indices) == 0:
                        return "No data for this movement", "", None, None, None
                    chosen_idx = np.random.choice(matching_indices)
                    epoch_data = app_state['demo_data'][chosen_idx]
                    predicted_class, confidence, probs = classifier.predict(epoch_data)
                    predicted_name = classifier.class_names[predicted_class]
                    # Update confusion matrix
                    session_confmat[selected_movement][predicted_name] += 1
                    # Plot confusion matrix
                    classes = ["left_hand", "right_hand", "left_leg", "right_leg"]
                    confmat = np.zeros((4, 4), dtype=int)
                    for i, true_m in enumerate(classes):
                        for j, pred_m in enumerate(classes):
                            confmat[i, j] = session_confmat[true_m][pred_m]
                    fig_confmat, ax = plt.subplots(figsize=(4, 4))
                    ax.imshow(confmat, cmap="Blues")
                    ax.set_xticks(np.arange(4))
                    ax.set_yticks(np.arange(4))
                    ax.set_xticklabels(classes, rotation=45, ha="right")
                    ax.set_yticklabels(classes)
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("True")
                    for i in range(4):
                        for j in range(4):
                            ax.text(j, i, str(confmat[i, j]), ha="center", va="center", color="black")
                    fig_confmat.tight_layout()
                    # Plot class probabilities
                    if isinstance(probs, dict):
                        probs_list = [probs.get(cls, 0.0) for cls in classes]
                    else:
                        probs_list = list(probs)
                    fig_probs, ax_probs = plt.subplots(figsize=(4, 2))
                    ax_probs.bar(classes, probs_list)
                    ax_probs.set_ylabel("Probability")
                    ax_probs.set_ylim(0, 1)
                    fig_probs.tight_layout()
                    # EEG plot
                    fig = create_eeg_plot(epoch_data, selected_movement, predicted_name, confidence, False)
                    # Close all open figures to avoid warnings
                    plt.close(fig_confmat)
                    plt.close(fig_probs)
                    plt.close(fig)
                    return predicted_name, f"{confidence:.2f}", fig, fig_probs, fig_confmat

                manual_btn.click(
                    fn=manual_classify,
                    inputs=[movement_dropdown],
                    outputs=[manual_predicted, manual_confidence, manual_plot, manual_probs, manual_confmat]
                )
    return demo

if __name__ == "__main__":
    demo = create_interface()
    demo.launch(server_name="0.0.0.0", server_port=7867)
