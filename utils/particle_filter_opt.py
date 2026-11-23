import logging
import math
import pickle
from copy import deepcopy
from pathlib import Path
from typing import List

# third party
import numpy as np
import scipy
from filterpy.monte_carlo import systematic_resample
from scipy.stats import multivariate_normal, norm

from configurations.configuration import Configuration
from driving_environment.vehicle import Vehicle
from driving_game.player import Player
from utils.data_structure import CartesianState, Observation
from utils.tdim_opt_predictor_with_qpplanner import TDIMOptPredictor

logger = logging.getLogger(__name__)

"""
partical filter to estimate SVO. work in process. 
"""


class ParticleFilterOpt:
    def __init__(
        self,
        ref_state,
        planning_problem_dict,
        ego_player,
        ego_follower,
        N,
        dt,
        vehicle: Vehicle,
        config: Configuration = None,
        players: List[Player] = None,
        scenario=None,
        initial_state=None,
        svo_ego=math.pi / 4,
        planning_problem_set=None,
        qp_planner_settings=None,
    ):
        """
        :param svo_ego: SVO of the ego vehicle, used when predicting the follower's response
        :param planning_problem_set: planning problems of the current run
        :param qp_planner_settings: QP planner settings of the current run
        :param ref_state: initial guess of IDM state
        :param n: dimension of a particle
        :param N: number of particles
        :param dt: time step
        :param v_0: desired velocity
        """
        self.ego_player = ego_player
        self.ego_follower = ego_follower
        self.svo_ego = svo_ego
        self.planning_problem_set = planning_problem_set
        self.qp_planner_settings = qp_planner_settings
        self.planning_problem_dict = planning_problem_dict
        self.players = players
        self.scenario = scenario
        self.n = len(ref_state)
        self.config = config
        self.ref_state = ref_state
        self.N = N  # num particles
        self.dt = dt
        self.a_range = 0.1
        self.sigma_pos = 2.6
        self.sigma_v = 1.6
        self.sigma_svo = 0.001
        self.r = 10  # length of observations considered in eitimation
        self.process_noise = np.array([0.005])  # [v, a, T, delta, lambda]
        self.t_start = self.players[1].sample_start_time
        # index of parameters in a particle
        # self.idx_v, self.idx_a, self.idx_T, self.idx_delta, self.idx_wv = 0, 1, 2, 3, 4
        # fixed idm parameters
        # self.v_0 = ref_state.v_0
        self.lw = 2.85  # todo: check lane_width
        self.p_hist = []
        self.res = []
        self.a_estimated = []
        self.a_observed = []
        self.a_pred_hist = []  # next step acc. history
        # todo: check coordinates
        self.curv_sys = vehicle.ref_path_lane.clcs
        # todo: check in lane change scenario
        self.initial_state = (
            initial_state if initial_state is not None else vehicle.state_list_cr[0]
        )
        # particle bounds for svo
        self.idx_svo = 0
        self.bounds = [
            [0, math.pi / 2]
        ]  # [-math.pi / 2, math.pi / 2] for competitive of obstacle
        self.observations = []
        self.follower_traj = []

    @staticmethod
    def gaussian_2d(x, y, sigma, a, b):
        """
        Calculate the probability density of a 2D Gaussian distribution.

        Parameters:
            x (float): Mean in the x-direction.
            y (float): Mean in the y-direction.
            sigma (float): Standard deviation.
            a (float): x-coordinate of the point.
            b (float): y-coordinate of the point.

        Returns:
            float: Probability density at point (a, b).
        """
        mean = [x, y]
        covariance = [[sigma**2, 0], [0, sigma**2]]
        distribution = multivariate_normal(mean=mean, cov=covariance)
        return distribution.pdf([a, b])

    def compute_score(
        self, states_pred: List[CartesianState], observations: List[CartesianState]
    ):
        """
        calculate: p(observations|states_pred) = p(pos) * p(velocity)
        """
        # print("states_pred", states_pred[0].time_step)
        # print("observations", observations[0].time_step)
        # assert (
        #     states_pred[0].time_step == observations[0].time_step
        # ), "different timestep"
        score = 1
        for i in range(len(states_pred)):
            p_pos = self.gaussian_2d(
                observations[i].position[0],
                observations[i].position[1],
                self.sigma_pos,
                states_pred[i].position[0],
                states_pred[i].position[1],
            )
            p_v = norm.pdf(
                states_pred[i].velocity,
                loc=observations[i].velocity,
                scale=self.sigma_v,
            )
            score *= p_pos * p_v
        return score

    def init(self):
        self.particles = self.create_initial_particles()
        self.p_hist.append(deepcopy(self.particles))
        self.weights = np.array([1.0 / self.N] * self.N)
        ## todo: first observation should be the cut-off state
        self.predict_initial(self.initial_state)

    def create_initial_particles(self):
        """
        init particles, columns are [v, a, T, delta, lambda]
        :param std: std for the first four
        :param mean: mean for the first four
        :param N: number of particles
        :param n: dimension
        :return:
        """
        particles = np.empty((self.N, self.n))
        # generate lambda uniformly
        particles[:, self.idx_svo] = np.random.uniform(
            self.bounds[self.idx_svo][0], self.bounds[self.idx_svo][1], size=self.N
        )
        return particles

    def init_mean_std(self):
        mean = np.array(
            [self.ref_state.v, self.ref_state.a, self.ref_state.T, self.ref_state.delta]
        )
        std = np.array([0.05, 0.05, 0.05, 0.05])
        return mean, std

    def predict_follower_traj(self, svo, initial_state):
        """
        predict the follower trajectory with the given svo
        :param svo:
        :param initial_state:
        :return:
        """
        try:
            predictor_obs = TDIMOptPredictor(
                self.svo_ego,
                svo,
                main_vehicle=self.ego_follower,
                ref_vehicle=self.ego_player,
                planning_problem_set=self.planning_problem_set,
                qp_planner_settings=self.qp_planner_settings,
                scenario=self.scenario,
                config=self.config,
                initial_state=initial_state,
                ego_id=self.ego_player.id,
            )
            predictor_obs.construct_problem()
            follower_traj = predictor_obs.solve()
        except Exception:
            logger.warning(
                "player %s: SVO particle predictor failed, using its observations",
                self.ego_follower.id,
                exc_info=True,
            )
            follower_traj = self.ego_follower.observations
        return follower_traj

    def predict_initial(self, initial_state):
        """
        process particles to k step
        :param particles:
        :param observation: observation of k-1 th step, [s, v, s_A, v_A, s_B, v_B, d, d_B]
        """
        for i in range(self.N):
            follower_traj = self.predict_follower_traj(
                self.particles[i][self.idx_svo], initial_state
            )
            self.follower_traj.append(follower_traj)

    def update_weights(self, a):
        # todo: tune the sigma
        w = scipy.stats.norm(a, self.a_range).pdf(self.a_estimated)
        # w = self.check_bounds(w)
        w += 1.0e-300  # avoid round-off to zero
        w /= sum(w)  # normalize
        return w

    def check_bounds(self, w):
        for k, p in enumerate(self.particles):
            for i in range(len(p)):
                if p[i] < self.bounds[i][0] or p[i] > self.bounds[i][1]:
                    w[k] = 0
                    break
        return w

    def get_estimation(self, w):
        means = np.average(self.particles, weights=w, axis=0)
        vars = np.average((self.particles - means) ** 2, weights=w, axis=0)
        return means, vars

    @staticmethod
    def neff(w):
        return 1.0 / np.sum(np.square(w))

    @staticmethod
    def resample_from_index(particles, weights, indexes):
        particles[:] = particles[indexes]
        weights.resize(len(particles))
        weights.fill(1.0 / len(weights))
        return particles

    def plot_particles_weights(self):
        from matplotlib import pyplot as plt  # plotting only

        for i in range(self.N):
            plt.scatter(self.particles[i][self.idx_svo], self.weights[i])
        plt.xlabel("svo")
        plt.ylabel("weight")
        plt.show()

    def estimate_one_step(self, observation: Observation, plot=False):
        """
        estimate parameters for one time step
        :param observation: an observation [s, v, s_A, v_A, s_B, v_B]
        :return:
        """
        # update weights acc. to k+1 th observation

        self.observations.append(observation)
        if len(self.observations) > self.r:
            self.observations = self.observations[-self.r :]
        for i in range(len(self.particles)):
            ## for now do not repredict for samples
            ## then perturb is not needed
            ## only update weights according to new observation
            initial_time_step = self.observations[0].time_step
            # print("initial_time_step + len(self.observations)", self.follower_traj[i][initial_time_step+ len(self.observations)])
            # print("observations length", len(self.observations))
            self.weights[i] = self.weights[i] * self.compute_score(
                self.follower_traj[i][
                    initial_time_step : initial_time_step + len(self.observations)
                ],
                self.observations,
            )
        self.weights = self.weights / np.sum(self.weights)
        if plot:
            self.plot_particles_weights()
        mu, var = self.get_estimation(self.weights)
        self.res.append(mu)
        # self.current_svo = mu
        # resample if too few effective particles
        if self.neff(self.weights) < self.N / 2:
            indexes = systematic_resample(self.weights)
            self.resample_from_index(self.particles, self.weights, indexes)
            assert np.allclose(self.weights, 1 / self.N)
        # get current estimation
        return mu

    def plot_result_svo(self, true_svo, save_plot=None, start_time=0):
        from matplotlib import pyplot as plt  # plotting only

        plt.figure()
        # plt.scatter([0]*self.N, self.p_hist[0][:, 4], color='k', marker=',', s=1)
        for k in range(len(self.res)):
            # plt.scatter([k] * self.N, self.p_hist[k][:, self.idx_svo], color='k', marker=',', s=1)
            if k == 0:
                plt.scatter(
                    start_time + k,
                    self.res[k][self.idx_svo],
                    marker="s",
                    color="r",
                    label="estimated SVO",
                )
            else:
                plt.scatter(
                    start_time + k, self.res[k][self.idx_svo], marker="s", color="r"
                )
        plt.plot(
            start_time + np.arange(len(self.res)),
            [true_svo] * len(self.res),
            label="true SVO",
        )
        plt.xlabel("time_step")
        plt.ylabel("$svo$")
        plt.xlim([0, 50])
        plt.ylim([-0.2, 1.57])
        save_dir = Path("./output/figures")
        if save_plot:
            filename = save_dir / "SVO Evolution.pdf"
            plt.savefig(filename, dpi=300, bbox_inches="tight", format="pdf")
            logger.info("saved %s", filename)
        plt.show()

    def save_result_svo(self, true_svo):
        if true_svo > 0.6:
            type = "court"
        else:
            type = "ag"
        with open(
            "../data/" + self.config.debug.type + "_particle_" + type + ".pkl", "wb"
        ) as outp:
            pickle.dump(self.res, outp, pickle.HIGHEST_PROTOCOL)
            pickle.dump(true_svo, outp, pickle.HIGHEST_PROTOCOL)
