"""
Geo-registration for Aerial AI Engine.

Projects pixel coordinates to WGS84 geographic coordinates using camera model,
pose estimation, and optional DEM for terrain correction.
"""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyproj
from pyproj import Transformer

from aerial.config import settings
from aerial.logging import get_logger

logger = get_logger(__name__)


@dataclass
class CameraIntrinsics:
    """Camera intrinsic parameters."""
    fx: float  # focal length x (pixels)
    fy: float  # focal length y (pixels)
    cx: float  # principal point x (pixels)
    cy: float  # principal point y (pixels)
    width: int
    height: int
    # Distortion coefficients (Brown-Conrady)
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    @classmethod
    def from_fov(cls, fov_deg: float, width: int, height: int) -> "CameraIntrinsics":
        """Create intrinsics from horizontal FOV."""
        fx = width / (2 * math.tan(math.radians(fov_deg) / 2))
        fy = fx  # Assume square pixels
        cx = width / 2
        cy = height / 2
        return cls(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)

    def get_projection_matrix(self) -> np.ndarray:
        """Get 3x3 camera matrix K."""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=np.float64)

    def undistort_points(self, points: np.ndarray) -> np.ndarray:
        """Undistort pixel coordinates using Brown-Conrady model."""
        # Normalize to camera coordinates
        x = (points[:, 0] - self.cx) / self.fx
        y = (points[:, 1] - self.cy) / self.fy

        r2 = x * x + y * y
        radial = 1 + self.k1 * r2 + self.k2 * r2 * r2 + self.k3 * r2 * r2 * r2
        tangential_x = 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)
        tangential_y = self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y

        x_undistorted = x * radial + tangential_x
        y_undistorted = y * radial + tangential_y

        # Denormalize
        points[:, 0] = x_undistorted * self.fx + self.cx
        points[:, 1] = y_undistorted * self.fy + self.cy
        return points


@dataclass
class CameraPose:
    """Camera pose in WGS84."""
    lat: float  # Latitude (degrees)
    lon: float  # Longitude (degrees)
    alt: float  # Altitude above ellipsoid (meters)
    yaw: float  # Yaw/heading (degrees, 0=North, clockwise)
    pitch: float  # Pitch (degrees, positive=down)
    roll: float  # Roll (degrees, positive=right wing down)
    # Uncertainty (1-sigma)
    pos_uncertainty_m: float = 1.0
    att_uncertainty_deg: float = 0.5

    def to_enu_origin(self) -> tuple[float, float, float]:
        """Get ENU origin (lat, lon, alt) for local tangent plane."""
        return (self.lat, self.lon, self.alt)

    def get_rotation_matrix(self) -> np.ndarray:
        """Get rotation matrix from camera frame to ENU."""
        # Camera frame: X=right, Y=down, Z=forward (optical axis)
        # ENU frame: X=east, Y=north, Z=up
        # Body frame (FLU): X=forward, Y=left, Z=up
        
        # For a nadir (downward-looking) camera, the camera-to-body rotation is fixed:
        # Camera Z (forward/optical) -> -Body Z (down)
        # Camera X (right) -> Body X (forward)
        # Camera Y (down) -> -Body Y (right, since Body Y is left)
        R_cam_body = np.array([
            [1, 0, 0],      # Cam X -> Body X
            [0, -1, 0],     # Cam Y -> -Body Y
            [0, 0, -1]      # Cam Z -> -Body Z
        ], dtype=np.float64)

        # Body to ENU via yaw, pitch, roll (Z-Y-X convention)
        yaw = math.radians(self.yaw)
        pitch = math.radians(self.pitch)
        roll = math.radians(self.roll)

        # R = R_z(yaw) * R_y(pitch) * R_x(roll)
        R_body_enu = np.array([
            [math.cos(yaw), -math.sin(yaw), 0],
            [math.sin(yaw), math.cos(yaw), 0],
            [0, 0, 1]
        ]) @ np.array([
            [math.cos(pitch), 0, math.sin(pitch)],
            [0, 1, 0],
            [-math.sin(pitch), 0, math.cos(pitch)]
        ]) @ np.array([
            [1, 0, 0],
            [0, math.cos(roll), -math.sin(roll)],
            [0, math.sin(roll), math.cos(roll)]
        ])

        return R_body_enu @ R_cam_body


@dataclass
class GeoRegistrationResult:
    """Result of geo-registration."""
    lat: float
    lon: float
    alt: float
    uncertainty_m: float
    # Covariance matrix in ENU (3x3)
    covariance_enu: np.ndarray | None = None


class GeoProjector:
    """
    Projects pixel coordinates to WGS84 geographic coordinates.

    Uses pinhole camera model with pose estimation.
    Supports DEM for terrain intersection.
    """

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        pose: CameraPose,
        dem_path: str | None = None,
    ):
        self.intrinsics = intrinsics
        self.pose = pose
        self.dem_path = dem_path
        self.dem_data = None
        self.dem_transform = None
        self._transformer_enu_wgs84 = None
        self._transformer_wgs84_enu = None
        self._init_transformers()
        self._load_dem()

    def _init_transformers(self) -> None:
        """Initialize coordinate transformers."""
        # Use Transverse Mercator centered at pose origin as local tangent plane approximation
        # This is a common approach for ENU (East-North-Up) local frame
        enu_crs = pyproj.CRS.from_proj4(
            f"+proj=tmerc +lat_0={self.pose.lat} +lon_0={self.pose.lon} +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m"
        )
        wgs84_crs = pyproj.CRS.from_epsg(4326)

        self._transformer_enu_wgs84 = Transformer.from_crs(enu_crs, wgs84_crs, always_xy=True)
        self._transformer_wgs84_enu = Transformer.from_crs(wgs84_crs, enu_crs, always_xy=True)

    def _load_dem(self) -> None:
        """Load DEM if provided."""
        if self.dem_path:
            try:
                import rasterio
                with rasterio.open(self.dem_path) as src:
                    self.dem_data = src.read(1)
                    self.dem_transform = src.transform
                    self.dem_crs = src.crs
                logger.info("dem_loaded", path=self.dem_path, shape=self.dem_data.shape)
            except Exception as e:
                logger.warning("dem_load_failed", path=self.dem_path, error=str(e))

    def pixel_to_ray(self, u: float, v: float) -> np.ndarray:
        """
        Convert pixel coordinates to normalized ray direction in camera frame.

        Returns unit vector [x, y, z] in camera frame (X=right, Y=down, Z=forward).
        """
        # Undistort
        point = np.array([[u, v]], dtype=np.float64)
        point = self.intrinsics.undistort_points(point)
        u, v = point[0]

        # Normalized image coordinates
        x = (u - self.intrinsics.cx) / self.intrinsics.fx
        y = (v - self.intrinsics.cy) / self.intrinsics.fy

        # Ray in camera frame (z=1 plane)
        ray = np.array([x, y, 1.0], dtype=np.float64)
        ray = ray / np.linalg.norm(ray)

        return ray

    def ray_to_enu(self, ray_cam: np.ndarray) -> np.ndarray:
        """Transform ray from camera frame to ENU frame."""
        R = self.pose.get_rotation_matrix()
        return R @ ray_cam

    def intersect_ground(self, ray_enu: np.ndarray, ground_alt: float | None = None) -> np.ndarray | None:
        """
        Intersect ray with ground plane.

        Returns ENU coordinates [east, north, up] of intersection.
        """
        # Camera position in ENU (at origin by definition)
        cam_pos = np.array([0.0, 0.0, 0.0])

        # Ray direction
        ray_dir = ray_enu / np.linalg.norm(ray_enu)

        # Ground altitude (relative to pose altitude)
        if ground_alt is None:
            ground_alt = 0.0  # Assume flat ground at pose altitude
        else:
            ground_alt = ground_alt - self.pose.alt

        # Check if ray points downward
        if ray_dir[2] >= 0:
            return None  # Ray points up or horizontal

        # Intersection with horizontal plane
        t = -cam_pos[2] / ray_dir[2]  # cam_pos[2] is 0, so t = 0... wait

        # Actually camera is at (0,0,0) in ENU, ground is at z = ground_alt
        # Ray: p = cam_pos + t * ray_dir
        # We want p[2] = ground_alt
        # 0 + t * ray_dir[2] = ground_alt
        t = ground_alt / ray_dir[2]

        if t <= 0:
            return None

        intersection = cam_pos + t * ray_dir
        return intersection

    def get_ground_alt_from_dem(self, east: float, north: float) -> float | None:
        """Get ground altitude from DEM at ENU coordinates."""
        if self.dem_data is None or self.dem_transform is None:
            return None

        try:
            # Convert ENU to DEM CRS coordinates
            # This is simplified - in production, proper CRS transformation needed
            row, col = ~self.dem_transform * (east, north)
            row, col = round(row), round(col)

            if 0 <= row < self.dem_data.shape[0] and 0 <= col < self.dem_data.shape[1]:
                return float(self.dem_data[row, col])
        except Exception:
            pass
        return None

    def project_pixel(self, u: float, v: float) -> GeoRegistrationResult | None:
        """
        Project single pixel to WGS84.

        Returns GeoRegistrationResult or None if projection fails.
        """
        # Pixel to camera ray
        ray_cam = self.pixel_to_ray(u, v)

        # Camera to ENU
        ray_enu = self.ray_to_enu(ray_cam)

        # Try DEM first for ground altitude
        # We need an initial guess to query DEM
        # Use flat ground intersection as first guess
        flat_intersection = self.intersect_ground(ray_enu, ground_alt=0.0)
        if flat_intersection is None:
            return None

        # Get refined ground altitude from DEM
        ground_alt = self.get_ground_alt_from_dem(flat_intersection[0], flat_intersection[1])
        if ground_alt is None:
            ground_alt = 0.0

        # Final intersection with terrain
        intersection = self.intersect_ground(ray_enu, ground_alt=ground_alt)
        if intersection is None:
            return None

        # Convert ENU to WGS84
        east, north, up = intersection
        lon, lat = self._transformer_enu_wgs84.transform(east, north)
        alt = self.pose.alt + up

        # Estimate uncertainty (simplified)
        uncertainty = self._estimate_uncertainty(u, v, ray_cam, ray_enu, intersection)

        return GeoRegistrationResult(
            lat=lat,
            lon=lon,
            alt=alt,
            uncertainty_m=uncertainty,
        )

    def project_bbox(
        self,
        bbox: list[float],  # [x, y, w, h] normalized
        frame_shape: tuple[int, int],
    ) -> GeoRegistrationResult | None:
        """Project bbox center to WGS84."""
        h, w = frame_shape
        cx = (bbox[0] + bbox[2] / 2) * w
        cy = (bbox[1] + bbox[3] / 2) * h
        return self.project_pixel(cx, cy)

    def project_polygon(
        self,
        polygon: list[list[float]],  # [[x, y], ...] normalized
        frame_shape: tuple[int, int],
    ) -> list[tuple[float, float]] | None:
        """Project polygon vertices to WGS84."""
        h, w = frame_shape
        results = []
        for x_norm, y_norm in polygon:
            u = x_norm * w
            v = y_norm * h
            result = self.project_pixel(u, v)
            if result:
                results.append((result.lon, result.lat))
        return results if results else None

    def _estimate_uncertainty(
        self,
        u: float,
        v: float,
        ray_cam: np.ndarray,
        ray_enu: np.ndarray,
        intersection: np.ndarray,
    ) -> float:
        """
        Estimate geo-registration uncertainty using error propagation.

        Simplified model: combines pose uncertainty, pixel noise, and DEM error.
        """
        # Pixel uncertainty (sub-pixel)
        pixel_sigma = 0.5  # pixels

        # Pose uncertainty
        pos_sigma = self.pose.pos_uncertainty_m
        att_sigma = math.radians(self.pose.att_uncertainty_deg)

        # Range to target
        range_m = np.linalg.norm(intersection)

        # Angular uncertainty from pixel noise
        angular_sigma = pixel_sigma / self.intrinsics.fx  # radians

        # Ground intersection uncertainty
        # d(range)/d(theta) = range / sin(theta) where theta is incidence angle
        incidence_angle = math.acos(abs(ray_enu[2]))  # Angle from vertical
        if incidence_angle < 1e-6:
            incidence_angle = 1e-6

        range_sigma = range_m * angular_sigma / math.sin(incidence_angle)

        # Horizontal position uncertainty
        horiz_sigma = math.sqrt(
            pos_sigma**2 +
            (range_m * att_sigma)**2 +
            range_sigma**2
        )

        return float(horiz_sigma)

    def batch_project(
        self,
        bboxes: list[list[float]],
        frame_shape: tuple[int, int],
    ) -> list[GeoRegistrationResult | None]:
        """Project multiple bboxes efficiently."""
        return [self.project_bbox(bbox, frame_shape) for bbox in bboxes]


def create_projector_from_metadata(
    metadata: dict[str, Any],
    frame_shape: tuple[int, int],
) -> GeoProjector | None:
    """
    Create GeoProjector from frame metadata.

    Expected metadata keys:
    - camera: {fx, fy, cx, cy, k1, k2, p1, p2, k3, width, height} or {fov_deg}
    - pose: {lat, lon, alt, yaw, pitch, roll, pos_uncertainty_m, att_uncertainty_deg}
    - dem_path: optional
    """
    try:
        camera_meta = metadata.get("camera", {})
        pose_meta = metadata.get("pose", {})
        dem_path = metadata.get("dem_path")

        # Intrinsics
        if "fx" in camera_meta:
            intrinsics = CameraIntrinsics(
                fx=camera_meta["fx"],
                fy=camera_meta["fy"],
                cx=camera_meta["cx"],
                cy=camera_meta["cy"],
                width=camera_meta["width"],
                height=camera_meta["height"],
                k1=camera_meta.get("k1", 0.0),
                k2=camera_meta.get("k2", 0.0),
                p1=camera_meta.get("p1", 0.0),
                p2=camera_meta.get("p2", 0.0),
                k3=camera_meta.get("k3", 0.0),
            )
        elif "fov_deg" in camera_meta:
            intrinsics = CameraIntrinsics.from_fov(
                camera_meta["fov_deg"],
                camera_meta.get("width", frame_shape[1]),
                camera_meta.get("height", frame_shape[0]),
            )
        else:
            # Default: assume 90 deg FOV
            intrinsics = CameraIntrinsics.from_fov(90.0, frame_shape[1], frame_shape[0])

        # Pose
        pose = CameraPose(
            lat=pose_meta.get("lat", 0.0),
            lon=pose_meta.get("lon", 0.0),
            alt=pose_meta.get("alt", settings.geo.default_altitude_m),
            yaw=pose_meta.get("yaw", 0.0),
            pitch=pose_meta.get("pitch", -90.0),  # Nadir
            roll=pose_meta.get("roll", 0.0),
            pos_uncertainty_m=pose_meta.get("pos_uncertainty_m", 1.0),
            att_uncertainty_deg=pose_meta.get("att_uncertainty_deg", 0.5),
        )

        return GeoProjector(intrinsics, pose, dem_path)

    except Exception as e:
        logger.exception("projector_creation_failed", error=str(e))
        return None
