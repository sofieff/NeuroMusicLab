"""
Sound Management System for EEG Motor Imagery Classification
-----------------------------------------------------------
Handles sound mapping, layering, and music composition based on motor imagery predictions.
Uses local SoundHelix audio files for different motor imagery classes.
"""

import numpy as np
import soundfile as sf
import os
from typing import Dict, List, Optional, Tuple
import threading
import time
from pathlib import Path
import tempfile

# Professional audio effects processor using scipy and librosa
from scipy import signal
import librosa

class AudioEffectsProcessor:
    @staticmethod
    def apply_echo(data: np.ndarray, samplerate: int, delay_time: float = 0.3, feedback: float = 0.4) -> np.ndarray:
        """Echo/delay effect (tempo-sync if delay_time is set to fraction of beat)."""
        try:
            delay_samples = int(delay_time * samplerate)
            echo_data = np.copy(data)
            for i in range(delay_samples, len(data)):
                echo_data[i] += feedback * echo_data[i - delay_samples]
            return 0.7 * data + 0.3 * echo_data
        except Exception as e:
            print(f"Echo failed: {e}")
            return data
    """Professional audio effects for DJ mode using scipy and librosa."""
    
    @staticmethod
    def apply_high_pass_filter(data: np.ndarray, samplerate: int, cutoff: float = 800.0) -> np.ndarray:
        """Apply high-pass filter to emphasize highs and cut lows."""
        try:
            # Design butterworth high-pass filter
            nyquist = samplerate / 2
            normalized_cutoff = cutoff / nyquist
            b, a = signal.butter(4, normalized_cutoff, btype='high', analog=False)
            
            # Apply filter
            filtered_data = signal.filtfilt(b, a, data)
            return filtered_data
        except Exception as e:
            print(f"High-pass filter failed: {e}")
            return data
    
    @staticmethod
    def apply_low_pass_filter(data: np.ndarray, samplerate: int, cutoff: float = 1200.0) -> np.ndarray:
        """Apply low-pass filter to emphasize lows and cut highs."""
        try:
            # Design butterworth low-pass filter
            nyquist = samplerate / 2
            normalized_cutoff = cutoff / nyquist
            b, a = signal.butter(4, normalized_cutoff, btype='low', analog=False)
            
            # Apply filter
            filtered_data = signal.filtfilt(b, a, data)
            return filtered_data
        except Exception as e:
            print(f"Low-pass filter failed: {e}")
            return data
    
    @staticmethod
    def apply_reverb(data: np.ndarray, samplerate: int, room_size: float = 0.5) -> np.ndarray:
        """Apply simple reverb effect using delay and feedback."""
        try:
            # Simple reverb using multiple delayed copies
            delay_samples = int(0.08 * samplerate)  # 80ms delay
            decay = 0.4 * room_size 
            
            # Create reverb buffer
            reverb_data = np.copy(data)
            
            # Add delayed copies with decay
            for i in range(3):
                delay = delay_samples * (i + 1)
                if delay < len(data):
                    gain = decay ** (i + 1)
                    reverb_data[delay:] += data[:-delay] * gain
            
            # Mix original with reverb
            return 0.7 * data + 0.3 * reverb_data
        except Exception as e:
            print(f"Reverb effect failed: {e}")
            return data
    
    @staticmethod
    def apply_echo(data: np.ndarray, samplerate: int, delay_time: float = 0.3, feedback: float = 0.4) -> np.ndarray:
        """Echo/delay effect (tempo-sync if delay_time is set to fraction of beat)."""
        try:
            delay_samples = int(delay_time * samplerate)
            echo_data = np.copy(data)
            for i in range(delay_samples, len(data)):
                echo_data[i] += feedback * echo_data[i - delay_samples]
            return 0.7 * data + 0.3 * echo_data
        except Exception as e:
            print(f"Echo failed: {e}")
            return data
    
    @staticmethod
    def apply_bass_boost(data: np.ndarray, samplerate: int, boost_db: float = 6.0) -> np.ndarray:
        """Apply bass boost using low-frequency shelving filter."""
        try:
            # Design low-shelf filter for bass boost
            freq = 200.0  # Bass frequency cutoff
            nyquist = samplerate / 2
            normalized_freq = freq / nyquist
            
            # Convert dB to linear gain
            gain = 10 ** (boost_db / 20)
            
            # Simple bass boost: amplify low frequencies
            b, a = signal.butter(2, normalized_freq, btype='low', analog=False)
            low_freq = signal.filtfilt(b, a, data)
            
            # Mix boosted lows with original
            boosted_data = data + (low_freq * (gain - 1))
            
            # Normalize to prevent clipping
            max_val = np.max(np.abs(boosted_data))
            if max_val > 0.95:
                boosted_data = boosted_data * 0.95 / max_val
            
            return boosted_data
        except Exception as e:
            print(f"Bass boost failed: {e}")
            return data
    
    # --- DJ MODE WRAPPER ---
    @staticmethod
    def process_layer_with_effects(audio_file: str, movement: str, active_effects: Dict[str, bool]) -> str:
        """Process a single layer with its corresponding DJ effect if active."""
        try:
            if not audio_file or not os.path.exists(audio_file):
                print(f"Invalid audio file: {audio_file}")
                return audio_file
            data, samplerate = sf.read(audio_file)
            if len(data.shape) > 1:
                data = np.mean(data, axis=1)
            processed_data = np.copy(data)

            # Map movement to effect
            effect_map = {
                "left_hand": AudioEffectsProcessor.apply_echo,
                "right_hand": AudioEffectsProcessor.apply_high_pass_filter,
                "left_leg": AudioEffectsProcessor.apply_reverb,
                "right_leg": AudioEffectsProcessor.apply_low_pass_filter,
            }
            effect_names = {
                "left_hand": "echo",
                "right_hand": "hpf",
                "left_leg": "rev",
                "right_leg": "lpf",
            }
            effect_func = effect_map.get(movement)
            effect_name = effect_names.get(movement, "clean")
            if active_effects.get(movement, False) and effect_func:
                processed_data = effect_func(processed_data, samplerate)
                suffix = f"_fx_{effect_name}"
            else:
                suffix = "_fx_clean"

            base_name = os.path.splitext(audio_file)[0]
            processed_file = f"{base_name}{suffix}.wav"
            try:
                sf.write(processed_file, processed_data, samplerate)
                print(f"🎛️ Layer processed: {os.path.basename(processed_file)}")
                return os.path.abspath(processed_file)
            except Exception as e:
                print(f"Failed to save processed layer: {e}")
                return os.path.abspath(audio_file)
        except Exception as e:
            print(f"Layer processing failed: {e}")
            return os.path.abspath(audio_file) if audio_file else None

class SoundManager:
    """
    Manages cyclic sound composition for motor imagery classification.
    Supports full-cycle composition with user-customizable movement-sound mappings.
    """
    
    def __init__(self, sound_dir: str = "sounds", include_neutral_in_cycle: bool = False):
            # Available sound files (define FIRST)
            self.available_sounds = [
                "1_SoundHelix-Song-6_(Bass).wav",
                "1_SoundHelix-Song-6_(Drums).wav", 
                "1_SoundHelix-Song-6_(Other).wav",
                "1_SoundHelix-Song-6_(Vocals).wav"
            ]

            self.sound_dir = Path(sound_dir)
            self.include_neutral_in_cycle = include_neutral_in_cycle
            
            # Composition state
            self.composition_layers = []  # All layers across all cycles
            self.current_cycle = 0
            self.current_step = 0  # Current step within cycle (0-5)
            self.cycle_complete = False
            self.completed_cycles = 0  # Track completed cycles for session management
            self.max_cycles = 2  # Rehabilitation session limit
            
            # DJ Effects phase management
            self.current_phase = "building"  # "building" or "dj_effects"
            # self.mixed_composition_file = None  # Path to current mixed composition
            self.active_effects = {  # Track which effects are currently active
                "left_hand": False,    # Volume fade
                "right_hand": False,   # Filter sweep
                "left_leg": False,     # Reverb
                "right_leg": False,    # Tempo modulation  
                #"tongue": False        # Bass boost
            }
        
            # All possible movements (neutral is optional for composition)
            self.all_movements = ["left_hand", "right_hand", "neutral", "left_leg", "tongue", "right_leg"]
            
            # Active movements that contribute to composition (excluding neutral and tongue)
            self.active_movements = ["left_hand", "right_hand", "left_leg", "right_leg"]
            
            # Current cycle's random movement sequence (shuffled each cycle)
            self.current_movement_sequence = []
            self.movements_completed = set()  # Track which movements have been successfully completed
            self._generate_new_sequence()
            
            # User-customizable sound mapping (can be updated after each cycle)
            # Assign each movement a unique sound file from available_sounds
            import random
            movements = ["left_hand", "right_hand", "left_leg", "right_leg"]
            sounds = self.available_sounds.copy()
            random.shuffle(sounds)
            self.current_sound_mapping = {movement: sound for movement, sound in zip(movements, sounds)}
            self.current_sound_mapping["neutral"] = None  # No sound for neutral/rest state
            
            # Available sound files
            self.available_sounds = [
                "1_SoundHelix-Song-6_(Bass).wav",
                "1_SoundHelix-Song-6_(Drums).wav", 
                "1_SoundHelix-Song-6_(Other).wav",
                "1_SoundHelix-Song-6_(Vocals).wav"
            ]
            
            # Load sound files
            self.loaded_sounds = {}
            self._load_sound_files()
            
            # Cycle statistics
            self.cycle_stats = {
                'total_cycles': 0,
                'successful_classifications': 0,
                'total_attempts': 0
            }
        
    def _load_sound_files(self):
        """Load all available sound files into memory."""
        for class_name, filename in self.current_sound_mapping.items():
            if filename is None:
                continue
                
            file_path = self.sound_dir / filename
            if file_path.exists():
                try:
                    data, sample_rate = sf.read(str(file_path))
                    self.loaded_sounds[class_name] = {
                        'data': data,
                        'sample_rate': sample_rate,
                        'file_path': str(file_path)
                    }
                    print(f"Loaded sound for {class_name}: {filename}")
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
            else:
                print(f"Sound file not found: {file_path}")
    
    def get_sound_for_class(self, class_name: str) -> Optional[Dict]:
        """Get sound data for a specific motor imagery class."""
        return self.loaded_sounds.get(class_name)
    
    def _generate_new_sequence(self):
        """Generate a new random sequence of movements for the current cycle."""
        import random
        # Choose which movements to include based on configuration
        # Always use exactly 5 movements per cycle
        movements_for_cycle = self.active_movements.copy()
        random.shuffle(movements_for_cycle)
        self.current_movement_sequence = movements_for_cycle[:5]
        self.movements_completed = set()
        cycle_size = len(self.current_movement_sequence)
        print(f"🎯 New random sequence ({cycle_size} movements): {' → '.join([m.replace('_', ' ').title() for m in self.current_movement_sequence])}")
        print(f"DEBUG: Movement sequence length = {len(self.current_movement_sequence)}")
    
    def get_current_target_movement(self) -> str:
        """Get the current movement the user should imagine."""
        if self.current_step < len(self.current_movement_sequence):
            return self.current_movement_sequence[self.current_step]
        return "cycle_complete"
    
    def get_next_random_movement(self) -> str:
        """Get a random movement from those not yet completed in this cycle."""
        # Use the same movement set as the current cycle
        cycle_movements = self.all_movements if self.include_neutral_in_cycle else self.active_movements
        remaining_movements = [m for m in cycle_movements if m not in self.movements_completed]
        if not remaining_movements:
            return "cycle_complete"
        
        import random
        return random.choice(remaining_movements)
    
    def process_classification(self, predicted_class: str, confidence: float, threshold: float = 0.7) -> Dict:
        """
        Process a classification result in the context of the current cycle.
        Uses random movement prompting - user can choose any movement at any time.
        
        Args:
            predicted_class: The predicted motor imagery class
            confidence: Confidence score
            threshold: Minimum confidence to add sound layer
            
        Returns:
            Dictionary with processing results and next action
        """
        self.cycle_stats['total_attempts'] += 1
        
        # Check if this movement was already completed in this cycle
        already_completed = predicted_class in self.movements_completed
        
        result = {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'above_threshold': confidence >= threshold,
            'already_completed': already_completed,
            'sound_added': False,
            'cycle_complete': False,
            'next_action': 'continue',
            'movements_remaining': len(self.current_movement_sequence) - len(self.movements_completed),
            'movements_completed': list(self.movements_completed)
        }
        
        # Check if prediction is above threshold and not already completed
        if result['above_threshold'] and not already_completed:
            # Get sound file for this movement
            sound_file = self.current_sound_mapping.get(predicted_class)
            
            if sound_file is None:
                # No sound for this movement (e.g., neutral), but still count as completed
                self.movements_completed.add(predicted_class)
                result['sound_added'] = False  # No sound, but movement completed
                self.cycle_stats['successful_classifications'] += 1
                cycle_size = len(self.current_movement_sequence)
                print(f"✓ Cycle {self.current_cycle+1}: {predicted_class} completed (no sound) ({len(self.movements_completed)}/{cycle_size} complete)")
            elif predicted_class in self.loaded_sounds:
                # Add sound layer
                layer_info = {
                    'cycle': self.current_cycle,
                    'step': len(self.movements_completed),  # Step based on number completed
                    'movement': predicted_class,
                    'sound_file': sound_file,
                    'confidence': confidence,
                    'timestamp': time.time(),
                    'sound_data': self.loaded_sounds[predicted_class]
                }
                self.composition_layers.append(layer_info)
                self.movements_completed.add(predicted_class)
                result['sound_added'] = True
                
                print(f"DEBUG: Added layer {len(self.composition_layers)}, total layers now: {len(self.composition_layers)}")
                print(f"DEBUG: Composition layers: {[layer['movement'] for layer in self.composition_layers]}")
                
                # Return individual sound file for this classification
                sound_path = os.path.join(self.sound_dir, sound_file)
                result['audio_file'] = sound_path if os.path.exists(sound_path) else None
                
                # Also create mixed composition for potential saving (but don't return it)
                mixed_file = self.get_current_mixed_composition()
                result['mixed_composition'] = mixed_file
                
                self.cycle_stats['successful_classifications'] += 1
                cycle_size = len(self.current_movement_sequence)
                print(f"✓ Cycle {self.current_cycle+1}: Added {sound_file} for {predicted_class} ({len(self.movements_completed)}/{cycle_size} complete)")
        
        # Check if cycle is complete (all movements in current sequence completed)
        cycle_movements = self.all_movements if self.include_neutral_in_cycle else self.active_movements
        if len(self.movements_completed) >= len(cycle_movements):
            result['cycle_complete'] = True
            result['next_action'] = 'remap_sounds'
            self.cycle_complete = True
            cycle_size = len(cycle_movements)
            print(f"🎵 Cycle {self.current_cycle+1} complete! All {cycle_size} movements successfully classified!")
        
        return result
    
    def start_new_cycle(self, new_sound_mapping: Dict[str, str] = None):
        """Start a new composition cycle with optional new sound mapping."""
        if new_sound_mapping:
            self.current_sound_mapping.update(new_sound_mapping)
            print(f"Updated sound mapping for cycle {self.current_cycle+2}")
        
        self.current_cycle += 1
        self.current_step = 0
        self.cycle_complete = False
        self.cycle_stats['total_cycles'] += 1
        
        # Generate new random sequence for this cycle
        self._generate_new_sequence()
        
        print(f"🔄 Starting Cycle {self.current_cycle+1}")
        if self.current_cycle == 1:
            print("💪 Let's create your first brain-music composition!")
        elif self.current_cycle == 2:
            print("� Great progress! Let's create your second composition!")
        else:
            print("�🎯 Imagine ANY movement - you can choose the order!")
    
    def should_end_session(self) -> bool:
        """Check if the rehabilitation session should end after max cycles."""
        return self.completed_cycles >= self.max_cycles
    
    def complete_current_cycle(self):
        """Mark current cycle as complete and track progress."""
        self.completed_cycles += 1
        print(f"✅ Cycle {self.current_cycle} completed! ({self.completed_cycles}/{self.max_cycles} compositions finished)")
    
    def transition_to_dj_phase(self):
        """Transition from building phase to DJ effects phase."""
        # Only start DJ mode if all 4 sound layers are present (not just movements completed)
        unique_sounds = set()
        for layer in self.composition_layers:
            if layer.get('sound_file'):
                unique_sounds.add(layer['sound_file'])
        print(f"DEBUG: Unique sound files in composition_layers: {unique_sounds}")
        print(f"DEBUG: Number of unique sounds: {len(unique_sounds)}")
        if len(unique_sounds) >= 4:
            self.current_phase = "dj_effects"
            # self._create_mixed_composition() 
            # just keep current stems running
            print("🎵 Composition Complete! Transitioning to DJ Effects Phase...")
            print("🎧 You are now the DJ! Use movements to control effects:")
            print("   👈 Left Hand: Volume Fade")
            print("   👉 Right Hand: High Pass Filter") 
            print("   🦵 Left Leg: Reverb Effect")
            print("   🦵 Right Leg: Low Pass Filter")
            #print("   👅 Tongue: Bass Boost")
            return True
        else:
            print("DEBUG: Not enough unique sounds to transition to DJ mode.")
        return False
    
    # def _create_mixed_composition(self):
    #     """Create a mixed audio file from all completed layers."""
    #     try:
    #         import hashlib
    #         movement_hash = hashlib.md5(str(sorted(self.movements_completed)).encode()).hexdigest()[:8]
    #         self.mixed_composition_file = os.path.abspath(f"mixed_composition_{movement_hash}.wav")
            
    #         # Try to use the first available completed movement's audio file
    #         for movement in self.movements_completed:
    #             if movement in self.current_sound_mapping and self.current_sound_mapping[movement] is not None:
    #                 sound_file = os.path.join(self.sound_dir, self.current_sound_mapping[movement])
    #                 if os.path.exists(sound_file):
    #                     self.mixed_composition_file = os.path.abspath(sound_file)
    #                     print(f"📀 Using existing audio as mixed composition: {self.mixed_composition_file}")
    #                     return
            
    #         # If file already exists, use it
    #         if os.path.exists(self.mixed_composition_file):
    #             print(f"📀 Using existing mixed composition: {self.mixed_composition_file}")
    #             return
            
    #         # Create actual mixed composition by layering completed sounds
    #         mixed_data = None
    #         sample_rate = 44100  # Default sample rate
            
    #         for movement in self.movements_completed:
    #             if movement in self.current_sound_mapping and self.current_sound_mapping[movement] is not None:
    #                 sound_file = os.path.join(self.sound_dir, self.current_sound_mapping[movement])
    #                 if os.path.exists(sound_file):
    #                     try:
    #                         data, sr = sf.read(sound_file)
    #                         sample_rate = sr
                            
    #                         # Convert stereo to mono
    #                         if len(data.shape) > 1:
    #                             data = np.mean(data, axis=1)
                            
    #                         # Initialize or add to mixed data
    #                         if mixed_data is None:
    #                             mixed_data = data * 0.8  # Reduce volume to prevent clipping
    #                         else:
    #                             # Ensure same length by padding shorter audio
    #                             if len(data) > len(mixed_data):
    #                                 mixed_data = np.pad(mixed_data, (0, len(data) - len(mixed_data)))
    #                             elif len(mixed_data) > len(data):
    #                                 data = np.pad(data, (0, len(mixed_data) - len(data)))
                                
    #                             # Mix the audio (layer them)
    #                             mixed_data += data * 0.8
    #                     except Exception as e:
    #                         print(f"Error mixing {sound_file}: {e}")
            
    #         # Save mixed composition or create silent fallback
    #         if mixed_data is not None:
    #             # Normalize to prevent clipping
    #             max_val = np.max(np.abs(mixed_data))
    #             if max_val > 0.95:
    #                 mixed_data = mixed_data * 0.95 / max_val
                
    #             sf.write(self.mixed_composition_file, mixed_data, sample_rate)
    #             print(f"📀 Mixed composition created: {self.mixed_composition_file} (FILE SAVING ENABLED)")
    #         else:
    #             # Create silent fallback file
    #             silent_data = np.zeros(int(sample_rate * 2))  # 2 seconds of silence
    #             sf.write(self.mixed_composition_file, silent_data, sample_rate)
    #             print(f"📀 Silent fallback composition created: {self.mixed_composition_file}")
                
    #     except Exception as e:
    #         print(f"Error creating mixed composition: {e}")
    #         # Create minimal fallback file with actual content
    #         self.mixed_composition_file = os.path.abspath("mixed_composition_fallback.wav")
    #         try:
    #             # Create a short silent audio file as fallback
    #             sample_rate = 44100
    #             silent_data = np.zeros(int(sample_rate * 2))  # 2 seconds of silence
    #             sf.write(self.mixed_composition_file, silent_data, sample_rate)
    #             print(f"📀 Silent fallback composition created: {self.mixed_composition_file}")
    #         except Exception as fallback_error:
    #             print(f"Failed to create fallback file: {fallback_error}")
    #             self.mixed_composition_file = None
    
    def toggle_dj_effect(self, movement: str) -> dict:
        """Toggle a DJ effect for the given movement and process the corresponding layer."""
        if self.current_phase != "dj_effects":
            return {"effect_applied": False, "message": "Not in DJ effects phase"}

        if movement not in self.active_effects:
            return {"effect_applied": False, "message": f"Unknown movement: {movement}"}

        # Toggle effect
        self.active_effects[movement] = not self.active_effects[movement]
        effect_status = "ON" if self.active_effects[movement] else "OFF"
        effect_names = {
            "left_hand": "Echo",
            "right_hand": "High Pass Filter",
            "left_leg": "Reverb Effect",
            "right_leg": "Low Pass Filter",
        }
        effect_name = effect_names.get(movement, movement)
        print(f"🎛️ {effect_name}: {effect_status}")

        # Find the audio file for this movement
        sound_file = self.current_sound_mapping.get(movement)
        audio_path = os.path.join(self.sound_dir, sound_file) if sound_file else None
        processed_file = None
        if audio_path and os.path.exists(audio_path):
            processed_file = AudioEffectsProcessor.process_layer_with_effects(
                audio_path, movement, self.active_effects
            )
        else:
            print(f"No audio file found for movement: {movement}")
            processed_file = None

        # For DJ phase, always play all base layers (with effects if toggled)
        all_layers = {}
        for m in self.active_movements:
            sf_name = self.current_sound_mapping.get(m)
            apath = os.path.join(self.sound_dir, sf_name) if sf_name else None
            if apath and os.path.exists(apath):
                all_layers[m] = AudioEffectsProcessor.process_layer_with_effects(
                    apath, m, self.active_effects
                )
        return {
            "effect_applied": True,
            "effect_name": effect_name,
            "effect_status": effect_status,
            "processed_layer": processed_file,
            "all_layers": all_layers
        }
        
    def get_cycle_success_rate(self) -> float:
        """Get success rate for current cycle."""
        if self.cycle_stats['total_attempts'] == 0:
            return 0.0
        return self.cycle_stats['successful_classifications'] / self.cycle_stats['total_attempts']
    
    def clear_composition(self):
        """Clear all composition layers."""
        self.composition_layers = []
        self.current_composition = None
        print("Composition cleared")
    
    def _get_audio_file_for_gradio(self, movement):
        """Get the actual audio file path for Gradio audio output"""
        if movement in self.current_sound_mapping:
            sound_file = self.current_sound_mapping[movement]
            audio_path = os.path.join(self.sound_dir, sound_file)
            if os.path.exists(audio_path):
                return audio_path
        return None

    def _mix_audio_files(self, audio_files: List[str]) -> str:
        """Mix multiple audio files into a single layered audio file."""
        if not audio_files:
            return None
            
        # Load all audio files and convert to mono
        audio_data_list = []
        sample_rate = None
        max_length = 0
        
        for file_path in audio_files:
            if os.path.exists(file_path):
                data, sr = sf.read(file_path)
                
                # Ensure data is numpy array and handle shape properly
                data = np.asarray(data)
                
                # Convert to mono if stereo/multi-channel
                if data.ndim > 1:
                    if data.shape[1] > 1:  # Multi-channel
                        data = np.mean(data, axis=1)
                    else:  # Single channel with extra dimension
                        data = data.flatten()
                
                # Ensure final data is 1D
                data = np.asarray(data).flatten()
                
                audio_data_list.append(data)
                if sample_rate is None:
                    sample_rate = sr
                max_length = max(max_length, len(data))
        
        if not audio_data_list:
            return None
        
        # Pad all audio to same length and mix
        mixed_audio = np.zeros(max_length)
        for data in audio_data_list:
            # Ensure data is 1D (flatten any remaining multi-dimensional arrays)
            data_flat = np.asarray(data).flatten()
            
            # Pad or truncate to match max_length
            if len(data_flat) < max_length:
                padded = np.pad(data_flat, (0, max_length - len(data_flat)), 'constant')
            else:
                padded = data_flat[:max_length]
            
            # Add to mix (normalize to prevent clipping)
            mixed_audio += padded / len(audio_data_list)
        
        # Create a unique identifier for this composition
        import hashlib
        composition_hash = hashlib.md5(''.join(sorted(audio_files)).encode()).hexdigest()[:8]

        # FILE SAVING ENABLED: Return first available audio file instead of creating mixed composition
        mixed_audio_path = os.path.join(self.sound_dir, f"mixed_composition_{composition_hash}.wav")
        
        # Since file saving is disabled, use the first available audio file from the list
        if audio_files:
            # Use the first audio file as the "mixed" composition
            first_audio_file = os.path.join(self.sound_dir, audio_files[0])
            if os.path.exists(first_audio_file):
                print(f"DEBUG: Using first audio file as mixed composition: {os.path.basename(first_audio_file)}")
                # Estimate BPM from the mixed composition audio file
                try:
                    import librosa
                    y, sr = librosa.load(first_audio_file, sr=None)
                    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
                    self.bpm = int(tempo)
                    print(f"Estimated BPM from track: {self.bpm}")
                except Exception as e:
                    print(f"Could not estimate BPM: {e}")
                return first_audio_file
        
        # Fallback: if mixed composition file already exists, use it
        if os.path.exists(mixed_audio_path):
            print(f"DEBUG: Reusing existing mixed audio file: {os.path.basename(mixed_audio_path)}")
            return mixed_audio_path
        
        # Final fallback: return first available base audio file
        base_files = ["1_SoundHelix-Song-6_(Vocals).wav", "1_SoundHelix-Song-6_(Drums).wav", "1_SoundHelix-Song-6_(Bass).wav", "1_SoundHelix-Song-6_(Other).wav"]
        for base_file in base_files:
            base_path = os.path.join(self.sound_dir, base_file)
            if os.path.exists(base_path):
                print(f"DEBUG: Using base audio file as fallback: {base_file} (FILE SAVING DISABLED)")
                return base_path
        
        return mixed_audio_path

    def get_current_mixed_composition(self) -> str:
        """Get the current composition as a mixed audio file."""
        # Get all audio files from current composition layers
        audio_files = []
        for layer in self.composition_layers:
            movement = layer.get('movement')
            if movement and movement in self.current_sound_mapping:
                sound_file = self.current_sound_mapping[movement]
                audio_path = os.path.join(self.sound_dir, sound_file)
                if os.path.exists(audio_path):
                    audio_files.append(audio_path)
        
        # Debug: print current composition state
        print(f"DEBUG: Current composition has {len(self.composition_layers)} layers: {[layer.get('movement') for layer in self.composition_layers]}")
        print(f"DEBUG: Audio files to mix: {[os.path.basename(f) for f in audio_files]}")
        
        return self._mix_audio_files(audio_files)

    def get_composition_info(self) -> Dict:
        """Get comprehensive information about current composition."""
        layers_by_cycle = {}
        for layer in self.composition_layers:
            cycle = layer['cycle']
            if cycle not in layers_by_cycle:
                layers_by_cycle[cycle] = []
            layers_by_cycle[cycle].append({
                'step': layer['step'],
                'movement': layer['movement'], 
                'sound_file': layer['sound_file'],
                'confidence': layer['confidence']
            })
        
        # Also track completed movements without sounds (like neutral)
        completed_without_sound = [mov for mov in self.movements_completed 
                                 if self.current_sound_mapping.get(mov) is None]
        
        return {
            'total_cycles': self.current_cycle + (1 if self.composition_layers else 0),
            'current_cycle': self.current_cycle + 1,
            'current_step': len(self.movements_completed) + 1,  # Current step in cycle
            'target_movement': self.get_current_target_movement(),
            'movements_completed': len(self.movements_completed),
            'movements_remaining': len(self.current_movement_sequence) - len(self.movements_completed),
            'cycle_complete': self.cycle_complete,
            'total_layers': len(self.composition_layers),
            'completed_movements': list(self.movements_completed),
            'completed_without_sound': completed_without_sound,
            'layers_by_cycle': layers_by_cycle,
            'current_mapping': self.current_sound_mapping.copy(),
            'success_rate': self.get_cycle_success_rate(),
            'stats': self.cycle_stats.copy()
        }
    
    def get_sound_mapping_options(self) -> Dict:
        """Get available sound mapping options for user customization."""
        return {
            'movements': self.all_movements,  # All possible movements for mapping
            'available_sounds': self.available_sounds,
            'current_mapping': self.current_sound_mapping.copy()
        }
    
    def update_sound_mapping(self, new_mapping: Dict[str, str]) -> bool:
        """Update the sound mapping for future cycles."""
        try:
            # Validate that all sounds exist
            for movement, sound_file in new_mapping.items():
                if sound_file not in self.available_sounds:
                    print(f"Warning: Sound file {sound_file} not available")
                    return False
                    
            self.current_sound_mapping.update(new_mapping)
            print("✓ Sound mapping updated successfully")
            return True
        except Exception as e:
            print(f"Error updating sound mapping: {e}")
            return False
    
    def reset_composition(self):
        """Reset the entire composition to start fresh."""
        self.composition_layers = []
        self.current_cycle = 0
        self.current_step = 0
        self.cycle_complete = False
        self.cycle_stats = {
            'total_cycles': 0,
            'successful_classifications': 0,
            'total_attempts': 0
        }
        print("🔄 Composition reset - ready for new session")
    
    def save_composition(self, output_path: str = "composition.wav"):
        """Save the current composition as a mixed audio file."""
        if not self.composition_layers:
            print("No layers to save")
            return False
            
        try:
            # For simplicity, we'll just save the latest layer
            # In a real implementation, you'd mix multiple audio tracks
            latest_layer = self.composition_layers[-1]
            sound_data = latest_layer['sound_data']
            
            sf.write(output_path, sound_data['data'], sound_data['sample_rate'])
            print(f"Composition saved to {output_path}")
            return True
            
        except Exception as e:
            print(f"Error saving composition: {e}")
            return False
    
    def get_available_sounds(self) -> List[str]:
        """Get list of available sound classes."""
        return list(self.loaded_sounds.keys())
