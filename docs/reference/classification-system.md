# Classification System

Two interfaces. `ClassificationSystem` is a flat set of codes and is what the
retrieval-based classifiers are written against; `HierarchicalClassificationSystem` adds
the parent/child accessors and is what the hierarchy traversal agent and taxonomy
refinement require. See [Classification Systems](../taxonomy/systems.md) for how to
implement one for your own taxonomy.

## Code

::: rac4os._shared.Code.Code

## ClassificationSystem

::: rac4os.classification_system.BaseClassificationSystem.ClassificationSystem

## HierarchicalClassificationSystem

::: rac4os.classification_system.BaseClassificationSystem.HierarchicalClassificationSystem

## Registry and dataset mapping

::: rac4os.classification_system.registry

## Bundled systems

::: rac4os.classification_system.systems.ClassificationSystems
    options:
      show_root_heading: false
      members_order: source
