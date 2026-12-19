"""Visible-state lattice planning and a scalar time-headway barrier filter."""

import math
import numpy as np

from controllers.highway.control import Control, lane_steering, neighbors, bumper_gap
from controllers.highway.decision_interface import DecisionInterface

PLANNERS = ("frenet_lattice", "cbf_qp")


def adjacent(world, current):
    return [y for y in world.lane_centers if 0 < abs(y-current) <= 4.1]


def clear_lane(world, target):
    lead, rear = neighbors(world,target)
    e = world.ego
    if rear and bumper_gap(rear,e) < 6 + 2*max(0,rear.vx-e.vx):
        return False
    return not lead or bumper_gap(e,lead) > 9 + 2*max(0,e.vx-lead.vx)


class Barrier:
    """Minimize (a-a_nom)^2 over actuator limits and affine headway constraints.

    h = gap - standstill - T v, so h_dot + k h >= 0 yields an upper
    bound on acceleration. An infeasible bound saturates at full braking.
    """
    def __init__(self, speed):
        self.speed = speed
        self.target = None

    def act(self, world):
        e = world.ego
        lane = min(world.lane_centers, key=lambda y:abs(e.y-y))
        if self.target is None or abs(self.target-e.y)<.45:
            self.target = lane
            front, _ = neighbors(world,lane)
            if front and front.vx < self.speed-2 and bumper_gap(e,front) < 2.2*e.speed+8:
                self.target = next((y for y in adjacent(world,lane) if clear_lane(world,y)),lane)
        upper = 3.
        for v in world.vehicles:
            if v.x <= e.x or min(abs(v.y-e.y),abs(v.y-self.target)) > 2.2:
                continue
            h = bumper_gap(e,v)-3.-1.25*e.speed
            upper = min(upper, (v.vx-e.vx+.85*h)/1.25)
        nominal = .85*(self.speed-e.speed)
        return Control(max(-8.,min(nominal,upper)),lane_steering(e,self.target)).limited(e.speed,e.length)


class Lattice:
    """Receding horizon search over quintic lateral and constant-acceleration profiles."""
    def __init__(self,speed):
        self.speed = speed
        self.target = None

    def act(self,world):
        e = world.ego
        lane = min(world.lane_centers,key=lambda y:abs(y-e.y))
        goals = [lane]
        if self.target is not None and abs(self.target-e.y)>.45:
            goals = [self.target]
        else:
            goals += [y for y in adjacent(world,lane) if clear_lane(world,y)]
        acceleration = np.array([-8.,-5.,-3.,-1.5,-.5,0.,1.,2.,3.])
        a = np.tile(acceleration,len(goals))[:,None]
        y = np.repeat(goals,len(acceleration))[:,None]
        t = np.arange(1,17)[None,:]*.2
        z = np.minimum(t/2.4,1.)
        lateral = e.y+(y-e.y)*z**3*(10-15*z+6*z*z)+e.vy*2.4*z*(1-z)**3*(1+3*z)
        duration = np.minimum(t,e.speed/np.maximum(-a,1e-8))
        along = e.x + e.speed*duration + .5*a*duration**2
        speed = np.maximum(e.speed+a*t,0.)
        cost = (.03*(self.speed-speed)**2 + .06*a**2).mean(axis=1) + (y[:,0]!=lane)*.8
        for car in world.vehicles:
            dx = car.x+car.vx*t-along
            dy = car.y+car.vy*t-lateral
            gap = np.abs(dx)-(e.length+car.length)/2
            relevant = np.abs(dy)<(car.width+e.width)/2+.25
            safe = np.where(dx>0, 2+speed+1.2*np.maximum(0,speed-car.vx), 4.)
            cost += np.sum(relevant*(.04*np.maximum(safe-gap,0)**2+1e4*(gap<.3)),axis=1)
        best = int(np.argmin(cost))
        self.target = float(y[best,0])
        command = float(a[best,0])
        # Stop between lattice velocity bins at low speed.
        front, _ = neighbors(world,self.target)
        if front and front.speed < .5 and bumper_gap(e,front)<5 and e.speed<1:
            command = -min(8.,5*e.speed)
        return Control(command,lane_steering(e,self.target)).limited(e.speed,e.length)


def create(name,speed=29.):
    cls = dict(zip(PLANNERS,(Lattice,Barrier)))[name]
    return DecisionInterface(cls(speed))
