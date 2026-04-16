## Copilot-SDK / Discovery World Integration



## Future Considerations
1. **Knowledge consolidation**: For 1000-step runs, add `save_note`/`get_notes` tools as a persistent scratch pad that survives compaction
2. **Vision model**: `get_visual_observation` requires vision-capable model; test on spatial navigation tasks
3. **Observation caching**: DW observations don't change between `tick()` calls — cache and refresh only after `perform_action`
