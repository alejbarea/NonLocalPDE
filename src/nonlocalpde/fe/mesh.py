"""
Mesh generation and wrapper for triangle library output.

This module provides:

* `generate_mesh`: a thin wrapper around `triangle.triangulate` for building
  conforming triangular meshes from polygon vertices/segments.
* `TriangleMesh`: a wrapper that extracts vertices and connectivity from
  triangle library output.
"""

import numpy as np
import triangle as tr
from typing import Tuple


def generate_mesh(points, segments=None, max_area=None) -> dict:
    """Build a triangular mesh from polygon vertices using the `triangle` library.

    Parameters
    ----------
    points : array-like, shape (N, 2)
        Polygon vertex coordinates.
    segments : array-like of int pairs, optional
        Polygon edges as pairs of vertex indices. If omitted, `triangle`
        triangulates the convex hull of `points`.
    max_area : float, optional
        Maximum triangle area constraint. If omitted, no area constraint.

    Returns
    -------
    dict
        The output of `triangle.triangulate`, containing at least the keys
        'vertices' and 'triangles'.
    """
    tri_input = {'vertices': np.array(points)}
    if segments is not None:
        tri_input['segments'] = np.array(segments)

    flags = 'q'
    if max_area is not None:
        flags += f'a{max_area:.4f}'

    return tr.triangulate(tri_input, flags)


class TriangleMesh:
    """
    A finite element mesh extracted from triangle library output.
    
    Attributes
    ----------
    vertices : ndarray, shape (num_nodes, 2)
        2D coordinates of mesh vertices (x, y).
    elements : ndarray, shape (num_elements, 3)
        Connectivity array. elements[k, i] is the global node index of the i-th
        vertex of element k. All elements are triangles (3 vertices per element).
    num_nodes : int
        Total number of mesh vertices.
    num_elements : int
        Total number of mesh triangles.
    """
    
    def __init__(self, tri_output: dict):
        """
        Initialize mesh from triangle library output.
        
        Parameters
        ----------
        tri_output : dict
            Output dictionary from triangle.triangulate(), which must contain:
            - 'vertices': ndarray of shape (num_nodes, 2) with vertex coordinates
            - 'triangles': ndarray of shape (num_elements, 3) with element connectivity
        """
        if 'vertices' not in tri_output:
            raise ValueError("tri_output must contain 'vertices' key")
        
        if 'triangles' not in tri_output:
            raise ValueError("tri_output must contain 'triangles' key. "
                           "Ensure triangle.triangulate() is called with flags that generate triangles (e.g., 'q', not 'p')")
        
        self.vertices = np.asarray(tri_output['vertices'], dtype=np.float64)
        self.elements = np.asarray(tri_output['triangles'], dtype=np.int32)
        
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 2:
            raise ValueError(f"vertices must have shape (num_nodes, 2), got {self.vertices.shape}")
        
        if self.elements.ndim != 2 or self.elements.shape[1] != 3:
            raise ValueError(f"triangles must have shape (num_elements, 3), got {self.elements.shape}")
        
        self.num_nodes = self.vertices.shape[0]
        self.num_elements = self.elements.shape[0]
    
    def get_element_vertices(self, elem_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the vertex coordinates of a single element.
        
        Parameters
        ----------
        elem_idx : int
            Element index.
        
        Returns
        -------
        vertices : ndarray, shape (3, 2)
            Coordinates of the three vertices of the element.
        node_indices : ndarray, shape (3,)
            Global node indices of the three vertices.
        """
        node_indices = self.elements[elem_idx]
        vertices = self.vertices[node_indices]
        return vertices, node_indices
    
    def get_all_element_vertices(self) -> np.ndarray:
        """
        Get all element vertices in a batch.
        
        Returns
        -------
        element_vertices : ndarray, shape (num_elements, 3, 2)
            element_vertices[k, i, :] are the coordinates of the i-th vertex of element k.
        """
        return self.vertices[self.elements]  # Shape: (num_elements, 3, 2)
    
    def get_boundary_edges(self) -> np.ndarray:
        """
        Extract boundary edges (edges belonging to only one element).
        
        Returns
        -------
        boundary_edges : ndarray, shape (num_boundary_edges, 2)
            Each row is a pair of global node indices forming a boundary edge.
        """
        # Count edge occurrences
        edges = {}
        
        for elem_idx, (n0, n1, n2) in enumerate(self.elements):
            # Three edges per element
            edge_list = [(min(n0, n1), max(n0, n1)),
                         (min(n1, n2), max(n1, n2)),
                         (min(n2, n0), max(n2, n0))]
            
            for edge in edge_list:
                if edge in edges:
                    edges[edge] += 1
                else:
                    edges[edge] = 1
        
        # Boundary edges appear exactly once
        boundary = np.array([edge for edge, count in edges.items() if count == 1])
        
        if len(boundary) == 0:
            return np.empty((0, 2), dtype=np.int32)
        
        return boundary.astype(np.int32)
