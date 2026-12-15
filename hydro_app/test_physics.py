"""Численные проверки А4. Запуск: python -m unittest -v test_physics"""
import unittest
import numpy as np
from system import parameters, speed, travel, ATM
from implementations.model import simulate, outcome, opening, angle_law, STARTS
from implementations.valve_optimization import golden_section, optimize_valve
from implementations.vessel_volume import find_vessel_volume
from implementations.newton_method import solve_right_boundary_newton
from research.experiments import reference
from research.scheme_comparison import verification, convergence, profiles
from research.multimaterial import composite
from research.newton_vs_iteration import iterations


class PhysicalChecks(unittest.TestCase):
    def test_exact_step_period_and_energy(self):
        for q in verification():
            self.assertLess(max(q['error'],q['period_error'],q['energy_error']),1e-10)

    def test_materials(self):
        steel,pe=parameters(),parameters('ПНД')
        self.assertTrue(1200<speed(steel)<1350)
        self.assertTrue(200<speed(pe)<400)
        self.assertLess(outcome(simulate(pe,.4),pe)['peak'],outcome(simulate(steel,.4),steel)['peak'])

    def test_grid_and_front(self):
        _,data=profiles(1.)
        for r in data.values():
            np.testing.assert_allclose(r,data['MOC'],atol=1e-12)
            self.assertLess(abs(r-np.rint(r)).max(),1e-12)
        _,d=profiles(.5)
        width=lambda v:np.sum((v>.01)&(v<.99))
        self.assertGreater(width(d['LF']),width(d['MOC']))
        self.assertGreater(d['MC'].max(),1.1)
        orders=[r['order'] for r in convergence()[-3:]]
        np.testing.assert_allclose(orders,[1,1,2],atol=.2)

    def test_interface(self):
        for method in ('linear','cubic'):
            a=composite(80,method)
            b=composite(160,method)
            self.assertGreater(a['time'],a['arrival'])
            self.assertLess(b['err'],a['err'])
        self.assertLess(b['err'],composite(160,'linear')['err'])

    def test_bad_initial_and_cavitation(self):
        with self.assertRaises(ValueError):
            simulate(parameters(P0=2*ATM,V0=4.),.5)
        p=parameters(lam=0.,V0=2.)
        s=simulate(p,0.)
        self.assertIn('cavitation',s['stopped_reason'])
        self.assertLessEqual(np.min(s['P'])+ATM,p['P_vap'])
        self.assertAlmostEqual((s['P'][1,-1]-p['P0'])/(p['rho']*speed(p)*p['V0']),1.,places=11)

    def test_valve_inlet(self):
        p=parameters()
        ans=solve_right_boundary_newton(-1.,p['P0'],.3,0.,0.,.01,p['P0'],p['P0']+ATM,speed(p),p)
        self.assertEqual(ans[-1],'air_ingestion')
        for v in (.2,.4,.6,.8):
            r=iterations(v)
            self.assertAlmostEqual(r['Ньютон']['value']/r['exact'],1.,places=7)
            if r['slope']>1: self.assertNotEqual(r['Простая итерация']['status'],'сошёлся')

    def test_gas_balance(self):
        p=parameters(Vg0=.006)
        s=simulate(p,.4,duration=6.)
        self.assertEqual(s['stopped_reason'],'completed')
        adiabatic=(s['P'][:,-1]+ATM)*s['Vg']**p['gamma']
        np.testing.assert_allclose(adiabatic/adiabatic[0],1.,rtol=1.e-11)
        q=s['Q_vessel']
        np.testing.assert_allclose(np.diff(s['Vg']),-.5*s['dt']*(q[:-1]+q[1:]),atol=1.e-14)
        v=opening
        tau=np.array([v(angle_law(.4)(t)) for t in s['t']])
        valve=tau*p['V0']*np.sqrt(s['P'][:,-1]/s['P'][0,-1])
        np.testing.assert_allclose(s['V'][:,-1],valve+4*q/(np.pi*p['D']**2),atol=1.e-10)

    def test_monotone_angle(self):
        for law in STARTS.values():
            a=angle_law(2.,law)
            x=np.array([a(t) for t in np.linspace(0.,3.,1001)])
            self.assertTrue(np.all(np.diff(x)<=1.e-12))
            self.assertTrue(np.all(np.diff([opening(z) for z in x])<=1.e-12))
            self.assertEqual(x[-1],0.)
        with self.assertRaises(ValueError): angle_law(1.,[1.,.4,.6,.5,0.])

    def test_golden_and_long_closure(self):
        self.assertAlmostEqual(golden_section(lambda x:(x-.25)**2,0.,1.,1e-8),.25,places=7)
        self.assertEqual(golden_section(lambda x:-x,0.,1.),1.)
        p=parameters(Nx=16)
        r=optimize_valve(5.,params=p,sweeps=1)
        self.assertGreaterEqual(r['duration'],5.+4*travel(p))
        self.assertLessEqual(r['peak'],r['initial'])
        self.assertTrue(np.all(np.diff(r['nodes'])<=0.))

    def test_volume_and_no_solution(self):
        p=parameters(Nx=40)
        d=find_vessel_volume(p)
        self.assertTrue(d['monotone'])
        self.assertAlmostEqual(d['volume'],14.01)
        self.assertLessEqual(d['long']['peak'],1.5)
        lower=simulate(dict(p,Vg0=d['bracket'][0]/1000),.4,duration=d['end'])
        self.assertGreater(outcome(lower,p)['peak'],1.5)
        self.assertIsNone(find_vessel_volume(p,max_l=1.)['volume'])

    def test_previous_short_window(self):
        p=parameters(K=2.e9,e=.001,P0=1.e5,V0=1.,lam=0.,Vg0=.030312890625,Nx=100)
        q=outcome(simulate(p,.02,duration=10.),p)
        self.assertGreater(q['at'],1.)
        self.assertGreater(q['peak'],4.)

    def test_published_data(self):
        for n in (40,80,160):
            d=reference('vessel'+str(n))
            self.assertTrue(d['short']['ok'] and d['long']['ok'])
            self.assertLessEqual(d['bracket'][1]-d['bracket'][0],d['tol'])
        for d in reference('starts'):
            self.assertTrue(np.all(np.diff(d['history'])<=0))
            self.assertLess(abs(d['fine']-d['peak']),.001)
            self.assertAlmostEqual(d['long'],d['peak'],places=6)
            p=parameters()
            self.assertAlmostEqual(outcome(simulate(p,2.,d['nodes']),p)['peak'],d['peak'],places=8)


if __name__=='__main__':
    unittest.main(verbosity=2)

