import unittest
import numpy as np
from environment import build_road, SCENARIOS, DEFAULT_TRACK
from vehicle import Vehicle
from collision import CollisionWorld
from kinematics import step, rollout, wrap_angle


class FrameworkTests(unittest.TestCase):
    def setUp(self):
        self.v = Vehicle()
        self.w = CollisionWorld(build_road('single'), self.v)

    def test_scenario_endpoints(self):
        for names in [*SCENARIOS, DEFAULT_TRACK]:
            with self.subTest(names=names):
                road = build_road(names)
                world = CollisionWorld(road, self.v)
                self.assertTrue(world.check_pose(road.start).free)
                self.assertTrue(world.check_pose(road.goal).free)

    def test_road_edge_and_endcap(self):
        self.assertTrue(self.w.in_collision([5,2.5,0]))
        self.assertTrue(self.w.in_collision([0,0,0]))
        self.assertTrue(self.w.in_collision([19,0,0]))
        self.assertFalse(self.w.in_collision([5,0,0]))

    def test_circle_and_rotated_box(self):
        self.assertTrue(self.w.in_collision([8,0,0]))
        road = build_road('curve_obstacle')
        world = CollisionWorld(road,self.v)
        o = road.obstacles[0]
        self.assertTrue(world.in_collision([o.x,o.y,o.theta]))

    def test_distance(self):
        wall, obstacle = self.w.point_distances([10,2])
        self.assertAlmostEqual(wall.distance,1)
        np.testing.assert_allclose(wall.direction,[0,-1])
        self.assertAlmostEqual(obstacle.distance,1.2)
        np.testing.assert_allclose(obstacle.direction,[0,1])
        self.assertLess(self.w.point_distances([10,0])[1].distance,0)
        self.assertLess(self.w.point_distances([10,4])[0].distance,0)

    def test_kinematics(self):
        p = [0,0,0]
        np.testing.assert_allclose(step(p,2,0,self.v),[2,0,0])
        np.testing.assert_allclose(step(p,-2,0,self.v),[-2,0,0])
        r = self.v.min_turn_radius
        np.testing.assert_allclose(step(p,r*np.pi/2,self.v.max_steer,self.v),[r,r,np.pi/2])
        q = step(p,2,-self.v.max_steer,self.v)
        np.testing.assert_allclose(step(q,-2,-self.v.max_steer,self.v),p,atol=1e-12)
        with self.assertRaises(ValueError): step(p,1,np.pi/2,self.v)

    def test_swept_collision(self):
        self.assertTrue(self.w.check_pose([5,0,0]).free)
        self.assertTrue(self.w.check_pose([14,0,0]).free)
        self.assertFalse(self.w.check_motion([5,0,0],9,0).free)
        self.assertFalse(self.w.check_segment([5,0,0],[14,0,0]).free)
        self.assertTrue(self.w.check_motion([2,0,0],2,0).free)
        self.assertTrue(self.w.check_motion([5,2,0],9,0).free)

    def test_u_turn_bicycle(self):
        road = build_road('u_turn')
        w = CollisionWorld(road,self.v)
        p = road.pose_at(8)
        steer = np.arctan(self.v.wheelbase/8)
        self.assertTrue(w.check_motion(p,8*np.pi,steer).free)
        np.testing.assert_allclose(step(p,8*np.pi,steer,self.v)[:2],road.pose_at(8+8*np.pi)[:2])
        self.assertFalse(w.check_segment(road.start,road.goal).free)

    def test_angle_wrap_and_rollout(self):
        self.assertAlmostEqual(wrap_angle(2*np.pi+.1),.1)
        p = rollout([2,0,0],2,.1,self.v)
        np.testing.assert_allclose(p[-1],step([2,0,0],2,.1,self.v))

if __name__ == '__main__': unittest.main()
