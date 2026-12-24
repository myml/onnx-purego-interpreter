package main

import (
	"encoding/json"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"sync"
)

const (
	defaultTTSSpeed        = 1.0
	minTTSSpeed            = 0.5
	maxTTSSpeed            = 2.0
	defaultTTSSilenceScale = 0.2
	minTTSSilenceScale     = 0.05
	maxTTSSilenceScale     = 0.5
)

// ttsSettings is shared by the web UI and the Wyoming/HA path.
type ttsSettings struct {
	Speed        float64 `json:"speed"`
	SilenceScale float64 `json:"silence_scale"`
}

type settingsValidationError struct {
	message string
}

func (e *settingsValidationError) Error() string {
	return e.message
}

func defaultTTSSettings() ttsSettings {
	return ttsSettings{
		Speed:        defaultTTSSpeed,
		SilenceScale: defaultTTSSilenceScale,
	}
}

func normalizeTTSSettings(value ttsSettings) (ttsSettings, error) {
	if math.IsNaN(value.Speed) || math.IsInf(value.Speed, 0) ||
		value.Speed < minTTSSpeed || value.Speed > maxTTSSpeed {
		return ttsSettings{}, &settingsValidationError{
			message: fmt.Sprintf("语速需在 %.1f–%.1f 之间", minTTSSpeed, maxTTSSpeed),
		}
	}
	if math.IsNaN(value.SilenceScale) || math.IsInf(value.SilenceScale, 0) ||
		value.SilenceScale < minTTSSilenceScale || value.SilenceScale > maxTTSSilenceScale {
		return ttsSettings{}, &settingsValidationError{
			message: fmt.Sprintf("句间停顿需在 %.2f–%.2f 之间", minTTSSilenceScale, maxTTSSilenceScale),
		}
	}
	// Match the page's slider steps so persisted values stay tidy.
	value.Speed = math.Round(value.Speed*10) / 10
	value.SilenceScale = math.Round(value.SilenceScale*20) / 20
	return value, nil
}

type settingsStore struct {
	mu    sync.RWMutex
	path  string
	value ttsSettings
}

func newSettingsStore(path string) (*settingsStore, error) {
	store := &settingsStore{
		path:  path,
		value: defaultTTSSettings(),
	}

	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			if err := store.writeLocked(store.value); err != nil {
				return nil, err
			}
			return store, nil
		}
		return nil, fmt.Errorf("read settings %s: %w", path, err)
	}

	var loaded ttsSettings
	if err := json.Unmarshal(data, &loaded); err != nil {
		log.Printf("settings: invalid JSON in %s, using defaults: %v", path, err)
		return store, nil
	}
	normalized, err := normalizeTTSSettings(loaded)
	if err != nil {
		log.Printf("settings: invalid values in %s, using defaults: %v", path, err)
		return store, nil
	}
	store.value = normalized
	return store, nil
}

func (s *settingsStore) Get() ttsSettings {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.value
}

// Update atomically applies a change, validates it, and writes it to disk.
func (s *settingsStore) Update(change func(ttsSettings) ttsSettings) (ttsSettings, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	normalized, err := normalizeTTSSettings(change(s.value))
	if err != nil {
		return ttsSettings{}, err
	}
	if err := s.writeLocked(normalized); err != nil {
		return ttsSettings{}, err
	}
	s.value = normalized
	return normalized, nil
}

func (s *settingsStore) writeLocked(value ttsSettings) error {
	dir := filepath.Dir(s.path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create settings directory: %w", err)
	}
	body, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	body = append(body, '\n')

	tmp, err := os.CreateTemp(dir, ".settings-*.tmp")
	if err != nil {
		return fmt.Errorf("create settings temp file: %w", err)
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)

	if _, err := tmp.Write(body); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("write settings: %w", err)
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("sync settings: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("close settings: %w", err)
	}
	if err := os.Chmod(tmpName, 0o644); err != nil {
		return fmt.Errorf("chmod settings: %w", err)
	}
	if err := os.Rename(tmpName, s.path); err != nil {
		return fmt.Errorf("replace settings: %w", err)
	}
	return nil
}
