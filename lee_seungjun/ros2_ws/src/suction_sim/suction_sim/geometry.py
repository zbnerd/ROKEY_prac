"""Metric geometry shared by the observation wrapper and episode runner."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_info(cls, info):
        values = (info.k[0], info.k[4], info.k[2], info.k[5])
        if not np.isfinite(values).all() or min(values[:2]) <= 0:
            raise ValueError("CameraInfo is missing calibrated pinhole intrinsics")
        return cls(*values)

    def pixel_to_point(self, u, v, depth):
        return np.array(((u-self.cx)*depth/self.fx, (v-self.cy)*depth/self.fy, depth))

    def point_to_pixel(self, xyz):
        x, y, z = xyz
        if z <= 0:
            raise ValueError("Point is behind the camera")
        return np.array((self.fx*x/z+self.cx, self.fy*y/z+self.cy))

    def intrinsic(self):
        return vars(self)


def stamp_ns(stamp):
    return stamp.sec*1_000_000_000+stamp.nanosec


def image_array(msg):
    types = {"rgb8":("u1",3), "bgr8":("u1",3), "16UC1":("u2",1), "32FC1":("f4",1)}
    typ, channels = types[msg.encoding]
    dt = np.dtype((">" if msg.is_bigendian else "<")+typ)
    if msg.height <= 0 or msg.width <= 0 or msg.step < msg.width*channels*dt.itemsize:
        raise ValueError("Invalid image dimensions or step")
    raw = np.ndarray((msg.height,msg.width,channels), dtype=dt, buffer=bytes(msg.data),
                     strides=(msg.step,channels*dt.itemsize,dt.itemsize))
    data = raw.astype(dt.newbyteorder("="),copy=True)
    if msg.encoding=="bgr8":
        data=data[:,:,::-1].copy()
    return data[:,:,0] if channels==1 else data


def depth_meters(msg):
    values = image_array(msg)
    if msg.encoding=="32FC1":
        return values.astype(np.float32)
    if msg.encoding=="16UC1":
        return values.astype(np.float32)/1000.
    raise ValueError("Expected metric 32FC1 or millimeter 16UC1 depth")


def valid_depth(z, near=.10, far=3.):
    return np.isfinite(z)&(z>=near)&(z<=far)


def point_and_normal(depth, camera, u, v, radius=5):
    point, normal, _, _ = surface_patch(depth, camera, u, v, radius)
    return point, normal


def surface_patch(depth, camera, u, v, radius=5):
    u,v=int(u),int(v)
    h,w=depth.shape
    if not (radius <= u < w-radius and radius <= v < h-radius):
        raise ValueError("Candidate is outside the calibrated interior")
    raw=float(depth[v,u])
    if not valid_depth(raw):
        raise ValueError("Candidate has invalid center depth")
    image=depth[v-radius:v+radius+1,u-radius:u+radius+1]
    yy,xx=np.mgrid[v-radius:v+radius+1,u-radius:u+radius+1]
    inliers=valid_depth(image)&(abs(image-raw)<.008)
    if inliers.sum()<max(16, int(.65*image.size)):
        raise ValueError("Insufficient local surface support")
    p=camera.pixel_to_point(xx[inliers],yy[inliers],image[inliers]).T
    cov=np.cov(p.T)
    weights,vectors=np.linalg.eigh(cov)
    if weights[1] <= 1e-8 or weights[0]/weights[1]>.13:
        raise ValueError("Local point cloud is not planar")
    center=camera.pixel_to_point(u,v,float(np.median(image[inliers])))
    normal=vectors[:,0]
    if normal@center>0:
        normal=-normal
    return center, normal, float(np.sqrt(max(0., weights[0]))), float(inliers.mean())


def rotation(quat):
    x,y,z,w=quat
    q=np.asarray(quat,dtype=float)
    n=float(q@q)
    if not math.isfinite(n) or n<1e-12:
        raise ValueError("Invalid quaternion")
    return np.array([[1-2*(y*y+z*z)/n,2*(x*y-z*w)/n,2*(x*z+y*w)/n],
                     [2*(x*y+z*w)/n,1-2*(x*x+z*z)/n,2*(y*z-x*w)/n],
                     [2*(x*z-y*w)/n,2*(y*z+x*w)/n,1-2*(x*x+y*y)/n]])


def outward_axis(axis, normal):
    axis=np.asarray(axis,dtype=float)
    norm=np.linalg.norm(axis)
    if not np.isfinite(norm) or norm<1e-8:
        raise ValueError("Missing direction axis")
    axis=axis/norm
    alignment=float(axis@normal)
    if abs(alignment)<.75:
        raise ValueError("Learned axis disagrees with the observed surface")
    return axis if alignment<0 else -axis


def suction_pose(axis, yaw):
    """Orient TCP +X along approach; roll follows a projected reference direction."""
    axis=np.asarray(axis,dtype=float)
    size=np.linalg.norm(axis)
    if not np.isfinite(size) or size<1e-8:
        raise ValueError("Invalid approach axis")
    x=axis/size
    tangent=np.array((-math.sin(yaw),math.cos(yaw),0.))
    y=tangent-(x@tangent)*x
    if np.linalg.norm(y)<1e-6:
        y=np.cross((0.,0.,1.),x)
    y/=np.linalg.norm(y)
    z=np.cross(x,y)
    return matrix_quaternion(np.stack((x,y,z),axis=1))


def matrix_quaternion(matrix):
    m=matrix
    candidates=np.array([1+m[0,0]-m[1,1]-m[2,2],1-m[0,0]+m[1,1]-m[2,2],
                         1-m[0,0]-m[1,1]+m[2,2],1+m.trace()])
    pivot=int(np.argmax(candidates))
    q=np.empty(4)
    if pivot==3:
        q[:3]=[m[2,1]-m[1,2],m[0,2]-m[2,0],m[1,0]-m[0,1]]
        q[3]=candidates[3]
    else:
        a,b,c=pivot,(pivot+1)%3,(pivot+2)%3
        q[a]=candidates[a]
        q[b]=m[a,b]+m[b,a]
        q[c]=m[a,c]+m[c,a]
        q[3]=m[c,b]-m[b,c]
    return q/np.linalg.norm(q)
