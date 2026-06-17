//! Bitboard grid representation for fast set operations.
//!
//! A compact representation where each cell is a single bit. Supports up to
//! 32×32 grids (1024 bits = 16 u64s). Operations like union, intersection,
//! and population count execute in a handful of instructions.

use crate::grid::Cell;
use std::collections::HashSet;

/// Maximum grid dimension supported by BitGrid.
pub const MAX_DIM: i32 = 32;

/// A compact bitboard for cell sets. Each row is a u64 (supports up to 32 columns).
/// For grids up to 32×32, this gives O(1) contains/set and O(rows) union/intersect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitGrid {
    rows: [u64; MAX_DIM as usize],
    pub width: i32,
    pub height: i32,
}

impl BitGrid {
    pub fn new(width: i32, height: i32) -> Self {
        debug_assert!(width <= MAX_DIM && height <= MAX_DIM);
        Self {
            rows: [0u64; MAX_DIM as usize],
            width: width.min(MAX_DIM),
            height: height.min(MAX_DIM),
        }
    }

    /// Create from a HashSet of cells.
    pub fn from_set(cells: &HashSet<Cell>, width: i32, height: i32) -> Self {
        let mut bg = Self::new(width, height);
        for &(x, y) in cells {
            bg.set(x, y);
        }
        bg
    }

    /// Create from an iterator of cells.
    pub fn from_iter(iter: impl Iterator<Item = Cell>, width: i32, height: i32) -> Self {
        let mut bg = Self::new(width, height);
        for (x, y) in iter {
            bg.set(x, y);
        }
        bg
    }

    #[inline(always)]
    pub fn contains(&self, x: i32, y: i32) -> bool {
        if x < 0 || x >= self.width || y < 0 || y >= self.height {
            return false;
        }
        (self.rows[y as usize] >> x as u32) & 1 == 1
    }

    #[inline(always)]
    pub fn contains_cell(&self, cell: Cell) -> bool {
        self.contains(cell.0, cell.1)
    }

    #[inline(always)]
    pub fn set(&mut self, x: i32, y: i32) {
        if x >= 0 && x < self.width && y >= 0 && y < self.height {
            self.rows[y as usize] |= 1u64 << x as u32;
        }
    }

    #[inline(always)]
    pub fn set_cell(&mut self, cell: Cell) {
        self.set(cell.0, cell.1);
    }

    #[inline(always)]
    pub fn clear(&mut self, x: i32, y: i32) {
        if x >= 0 && x < self.width && y >= 0 && y < self.height {
            self.rows[y as usize] &= !(1u64 << x as u32);
        }
    }

    #[inline(always)]
    pub fn clear_cell(&mut self, cell: Cell) {
        self.clear(cell.0, cell.1);
    }

    /// Reset all bits to zero.
    pub fn clear_all(&mut self) {
        self.rows = [0u64; MAX_DIM as usize];
    }

    /// Count of set bits.
    pub fn count(&self) -> u32 {
        self.rows[..self.height as usize]
            .iter()
            .map(|r| r.count_ones())
            .sum()
    }

    pub fn is_empty(&self) -> bool {
        self.rows[..self.height as usize].iter().all(|&r| r == 0)
    }

    /// Bitwise OR (union).
    pub fn union(&self, other: &BitGrid) -> BitGrid {
        let mut result = self.clone();
        for i in 0..self.height as usize {
            result.rows[i] |= other.rows[i];
        }
        result
    }

    /// Bitwise OR in-place.
    pub fn union_inplace(&mut self, other: &BitGrid) {
        for i in 0..self.height as usize {
            self.rows[i] |= other.rows[i];
        }
    }

    /// Bitwise AND (intersection).
    pub fn intersect(&self, other: &BitGrid) -> BitGrid {
        let mut result = self.clone();
        for i in 0..self.height as usize {
            result.rows[i] &= other.rows[i];
        }
        result
    }

    /// Bitwise AND-NOT (self & !other): cells in self but not in other.
    pub fn difference(&self, other: &BitGrid) -> BitGrid {
        let mut result = self.clone();
        for i in 0..self.height as usize {
            result.rows[i] &= !other.rows[i];
        }
        result
    }

    /// Bitwise NOT (complement within bounds).
    pub fn complement(&self) -> BitGrid {
        let mask = if self.width >= 64 {
            u64::MAX
        } else {
            (1u64 << self.width as u32) - 1
        };
        let mut result = self.clone();
        for i in 0..self.height as usize {
            result.rows[i] = !self.rows[i] & mask;
        }
        result
    }

    /// Check if self is a subset of other.
    pub fn is_subset_of(&self, other: &BitGrid) -> bool {
        for i in 0..self.height as usize {
            if self.rows[i] & !other.rows[i] != 0 {
                return false;
            }
        }
        true
    }

    /// Iterate over all set cells.
    pub fn iter(&self) -> BitGridIter<'_> {
        BitGridIter {
            grid: self,
            row: 0,
            remaining: self.rows[0],
        }
    }

    /// Convert to HashSet<Cell> for compatibility.
    pub fn to_set(&self) -> HashSet<Cell> {
        self.iter().collect()
    }

    /// Fill a rectangular region.
    pub fn fill_rect(&mut self, x0: i32, y0: i32, x1: i32, y1: i32) {
        let x0 = x0.max(0);
        let y0 = y0.max(0);
        let x1 = x1.min(self.width - 1);
        let y1 = y1.min(self.height - 1);
        if x0 > x1 || y0 > y1 {
            return;
        }
        let mask = if x1 - x0 + 1 >= 64 {
            u64::MAX
        } else {
            ((1u64 << (x1 - x0 + 1) as u32) - 1) << x0 as u32
        };
        for y in y0..=y1 {
            self.rows[y as usize] |= mask;
        }
    }
}

pub struct BitGridIter<'a> {
    grid: &'a BitGrid,
    row: i32,
    remaining: u64,
}

impl<'a> Iterator for BitGridIter<'a> {
    type Item = Cell;

    fn next(&mut self) -> Option<Cell> {
        loop {
            if self.remaining != 0 {
                let bit = self.remaining.trailing_zeros() as i32;
                self.remaining &= self.remaining - 1; // clear lowest set bit
                return Some((bit, self.row));
            }
            self.row += 1;
            if self.row >= self.grid.height {
                return None;
            }
            self.remaining = self.grid.rows[self.row as usize];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_set_and_contains() {
        let mut bg = BitGrid::new(20, 20);
        assert!(!bg.contains(5, 5));
        bg.set(5, 5);
        assert!(bg.contains(5, 5));
        assert!(!bg.contains(5, 6));
        assert_eq!(bg.count(), 1);
    }

    #[test]
    fn test_union() {
        let mut a = BitGrid::new(10, 10);
        let mut b = BitGrid::new(10, 10);
        a.set(1, 1);
        a.set(2, 2);
        b.set(2, 2);
        b.set(3, 3);
        let u = a.union(&b);
        assert!(u.contains(1, 1));
        assert!(u.contains(2, 2));
        assert!(u.contains(3, 3));
        assert_eq!(u.count(), 3);
    }

    #[test]
    fn test_intersect() {
        let mut a = BitGrid::new(10, 10);
        let mut b = BitGrid::new(10, 10);
        a.set(1, 1);
        a.set(2, 2);
        b.set(2, 2);
        b.set(3, 3);
        let i = a.intersect(&b);
        assert!(!i.contains(1, 1));
        assert!(i.contains(2, 2));
        assert!(!i.contains(3, 3));
        assert_eq!(i.count(), 1);
    }

    #[test]
    fn test_difference() {
        let mut a = BitGrid::new(10, 10);
        let mut b = BitGrid::new(10, 10);
        a.set(1, 1);
        a.set(2, 2);
        b.set(2, 2);
        let d = a.difference(&b);
        assert!(d.contains(1, 1));
        assert!(!d.contains(2, 2));
        assert_eq!(d.count(), 1);
    }

    #[test]
    fn test_iter() {
        let mut bg = BitGrid::new(10, 10);
        bg.set(0, 0);
        bg.set(3, 5);
        bg.set(9, 9);
        let cells: Vec<Cell> = bg.iter().collect();
        assert_eq!(cells.len(), 3);
        assert!(cells.contains(&(0, 0)));
        assert!(cells.contains(&(3, 5)));
        assert!(cells.contains(&(9, 9)));
    }

    #[test]
    fn test_fill_rect() {
        let mut bg = BitGrid::new(10, 10);
        bg.fill_rect(2, 2, 4, 4);
        assert_eq!(bg.count(), 9); // 3×3
        assert!(bg.contains(2, 2));
        assert!(bg.contains(4, 4));
        assert!(!bg.contains(1, 2));
        assert!(!bg.contains(5, 4));
    }

    #[test]
    fn test_from_set() {
        let mut s = HashSet::new();
        s.insert((1, 2));
        s.insert((3, 4));
        let bg = BitGrid::from_set(&s, 10, 10);
        assert!(bg.contains(1, 2));
        assert!(bg.contains(3, 4));
        assert_eq!(bg.count(), 2);
    }

    #[test]
    fn test_out_of_bounds() {
        let mut bg = BitGrid::new(10, 10);
        bg.set(-1, 5); // no-op
        bg.set(10, 5); // no-op
        assert!(!bg.contains(-1, 5));
        assert!(!bg.contains(10, 5));
        assert_eq!(bg.count(), 0);
    }
}
