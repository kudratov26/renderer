//! Snapshot-based undo/redo.
//!
//! Before a mutating operation the app pushes a clone of the current
//! [`Scene`] onto the undo stack. Undo swaps the current scene with the top
//! of the stack (pushing the displaced scene onto the redo stack), and vice
//! versa. Scenes are small (dozens of objects), so full snapshots are cheap
//! and much less error-prone than per-operation inverse commands.

use crate::scene::Scene;

#[derive(Clone, Debug)]
pub struct History {
    undo_stack: Vec<Scene>,
    redo_stack: Vec<Scene>,
    capacity: usize,
}

pub const DEFAULT_CAPACITY: usize = 100;

impl Default for History {
    fn default() -> Self {
        Self::new(DEFAULT_CAPACITY)
    }
}

impl History {
    pub fn new(capacity: usize) -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            capacity: capacity.max(1),
        }
    }

    /// Record the state *before* a change. Clears the redo stack, as any new
    /// change invalidates the previously undone future.
    pub fn push(&mut self, previous: Scene) {
        if self.undo_stack.last() == Some(&previous) {
            return;
        }
        self.undo_stack.push(previous);
        while self.undo_stack.len() > self.capacity {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }

    /// Undo: returns the scene to restore, given the current scene.
    pub fn undo(&mut self, current: &Scene) -> Option<Scene> {
        let previous = self.undo_stack.pop()?;
        self.redo_stack.push(current.clone());
        Some(previous)
    }

    /// Redo: returns the scene to restore, given the current scene.
    pub fn redo(&mut self, current: &Scene) -> Option<Scene> {
        let next = self.redo_stack.pop()?;
        self.undo_stack.push(current.clone());
        while self.undo_stack.len() > self.capacity {
            self.undo_stack.remove(0);
        }
        Some(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::MeshKind;

    #[test]
    fn undo_and_redo_round_trip() {
        let mut history = History::default();
        let mut scene = Scene::empty();
        let id = scene.add_object(MeshKind::Cube);

        history.push(scene.clone());
        assert!(scene.set_location(id, [5.0, 1.0, 0.0]));
        assert!(history.can_undo());

        let restored = history.undo(&scene).unwrap();
        assert_eq!(
            restored.get(id).unwrap().transform.location,
            [0.0, 1.0, 0.0]
        );
        assert!(history.can_redo());

        let redone = history.redo(&restored).unwrap();
        assert_eq!(redone.get(id).unwrap().transform.location, [5.0, 1.0, 0.0]);
    }

    #[test]
    fn new_change_clears_redo() {
        let mut history = History::default();
        let mut scene = Scene::empty();
        scene.add_object(MeshKind::Cube);
        history.push(scene.clone());
        scene.add_object(MeshKind::Sphere);
        let _ = history.undo(&scene).unwrap();
        assert!(history.can_redo());
        history.push(Scene::empty());
        assert!(!history.can_redo());
        assert!(history.redo(&scene).is_none());
    }

    #[test]
    fn undo_on_empty_history_returns_none() {
        let mut history = History::default();
        assert!(history.undo(&Scene::empty()).is_none());
        assert!(history.redo(&Scene::empty()).is_none());
        assert!(!history.can_undo() && !history.can_redo());
    }

    #[test]
    fn capacity_is_enforced() {
        let mut history = History::new(3);
        for i in 0..10 {
            let mut scene = Scene::empty();
            scene.next_id = i + 1;
            history.push(scene);
        }
        assert_eq!(history.undo_len(), 3);
    }

    #[test]
    fn create_delete_undo_workflow() {
        // Simulate the editor's create -> delete -> undo -> undo flow.
        let mut history = History::default();
        let mut scene = Scene::empty();

        history.push(scene.clone());
        let id = scene.add_object(MeshKind::Cone);
        assert_eq!(scene.len(), 1);

        history.push(scene.clone());
        assert!(scene.delete(id));
        assert!(scene.is_empty());

        scene = history.undo(&scene).unwrap();
        assert_eq!(scene.len(), 1);
        assert_eq!(scene.selected_id, Some(id));

        scene = history.undo(&scene).unwrap();
        assert!(scene.is_empty());
    }
}
