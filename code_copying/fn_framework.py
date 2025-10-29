import os
import re
from collections import namedtuple
from collections import deque
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

Experience = namedtuple("Experience", ["s", "a", "r", "n_s", "d"])

class QNetwork(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dims=(128, 128)):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FNAgent():
    def __init__(self, epsilon, actions):
        self.epsilon = epsilon
        self.actions = actions
        self.model = None
        self.estimate_probs = False
        self.initialized = False
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model_config = None
    
    def save(self, model_path):
        assert self.model is not None, "モデルが初期化されていません"
        checkpoint = {
            "state_dict": self.model.state_dict(),
            "config": self._model_config,
        }
        torch.save(checkpoint, model_path)
    
    @classmethod
    def load(cls, env, model_path, epsilon=0.0001):
        actions = list(range(env.action_space.n))
        agent = cls(epsilon, actions)
        checkpoint = torch.load(model_path, map_location="cpu")
        cfg = checkpoint.get("config")
        if cfg is None:
            obs = env.reset()
            if isinstance(obs, tuple):  # gymnasium 対応: (obs, info)
                obs = obs[0]
            input_dim = int(np.array(obs).ravel().shape[0])
            cfg = {"input_dim": input_dim, "output_dim": len(actions), "hidden_dims": (128, 128)}
            
        agent._model_config = cfg
        agent.model = QNetwork(**cfg).to(agent.device)
        agent.model.load_state_dict(checkpoint["state_dict"])
        agent.mode.eval()
        agent.initialized = True
        return agent
    
    def initialize(self, experiences):
        raise NotImplementedError("you have to implement initialize method")
    
    def estimate(self, s):
        raise NotImplementedError("you have to implement estimate method")
    
    def update(self, experiences, gamma):
        raise NotImplementedError("you have to implement update method")
    
    def policy(self, s):
        if np.random.random() < self.epsilon or not self.initialized:
            return np.random.randint(len(self.actions))
        else:
            estimates = self.estimate(s)
            if self.estimate_probs:
                action = np.random.choice(self.actions, size=1, p=estimates)[0]
                return action
            else:
                return np.argmax(estimates)
    
    def play(self, env, episode_count=5, render=True):
        for e in range(episode_count):
            out = env.reset()
            if isinstance(out, tuple):
                s = out[0]
            else:
                s = out
            done = False
            episode_reward = 0
            
            while not done:
                if render:
                    env.render()
                a = self.policy(s)
                step_out = env.step(a)
                if len(step_out) ==5:
                    n_state, reward, terminated, truncated, info = step_out
                    done = terminated or truncated
                else:
                    n_state, reward, done, info = step_out
                
                episode_reward += reward
                s = n_state
            
            if not render:
                print("get reward {}".format(episode_reward))


class Trainer():
    def __inti__(self, buffer_size=1024, batch_size=32, gamma=0.9, report_interval=10, log_dir=""):
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.gamma = gamma
        self.report_interval = report_interval
        self.logger = Logger(log_dir, self.trainer_name)
        self.experience = deque(maxlen=buffer_size)
        self.training = False
        self.training_count = 0
        self.reward_log = []
    
    @property
    def trainer_name(self):
        class_name = self.__class__.__name__
        snaked = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", class_name)
        snaked = re.sub("([a-z0-9])([A-Z])", r"\1_\2", snaked).lower()
        snaked = snaked.replace("_trainer", "")
        return snaked
    
    def train_loop(self, env, agent, episode=200, initial_count=-1, render=False, observe_interval=0):
        self.experiences = deque(maxlen=self.buffer_size)
        self.training = False
        self.training_count = 0
        self.reward_log = []
        frames = []
        
        for i in range(episode):
            s = env.reset()
            done = False
            step_count = 0
            self.episode_begin(i, agent)
            while not done:
                if render:
                    env.render()
                if self.training and observe_interval > 0 and\
                    (self.trainig_count == 1 or self.training_count % observe_interval == 0):
                    frames.append(s)
                    a = agent.policy(s)
                    n_state, reward, done, info = env.step(a)
                    e = Experience(s, a, reward, n_state, done)
                    self.experiences.append(e)
                    if not self.training and \
                        len(self.experiences) == self.buffer_size:
                        self.begin_train(i, agent)
                        self.training = True
                    
                    self.step(i, step_count, agent, e)
                    
                    s = n_state
                    step_count += 1
                    
                else:
                    self.episode_end(i, step_count, agent)
                    
                    if not self.training and \
                        initial_count > 0 and i >= initial_count:
                        self.begin_train(i, agent)
                        self.training = True
                        
                    if self.training:
                        if len(frames) > 0:
                            self.logger.write_image(self.training_count, frames)
                            frames = []
                        self.training_count += 1
    
    def episode_begin(self, episode, agent):
        pass
    
    def begin_train(self, episode, agent):
        pass
    
    def step(self, episode, step_count, agent, experience):
        pass
    
    def episode_end(self, episode, step_count, agent):
        pass
    
    def is_event(self, count, interval):
        return True if count!= 0 and count % interval == 0 else False
    
    def get_recent(self, count):
        recent = range(len(self.experiences) - count, len(self.experiences))
        return [self.experiences[i] for i in recent]



class Observer():
    def __init__(self, env):
        self._env = env
    
    @property
    def action_space(self):
        return self._env.action.space
    
    @property
    def observation_space(self):
        return self._env.observation_space
    
    def reset(self):
        return self.transform(self._env.reset())
    
    def render(self):
        self._env.render(mode="human")
    
    def step(self, action):
        n_state, reward, done, info = self._env.step(action)
        return self.transform(n_state), reward, done, info
    
    def transform(self, state):
        raise NotImplementedError("You have to implement transform method.")



class Logger():
    def __init__(self, log_dir="", dir_name=""):
        self.log_dir = log_dir
        if not log_dir:
            self.log_dir = os.path.join(os.path.dirname(__file__), "logs")
            if not os.path.exists(self.log_dir):
                os.mkdir(self.log_dir)
        
        self._writer = SummaryWriter(log_dir=self.log_dir)
        
    @property
    def writer(self) -> SummaryWriter:
        return self._writer
    
    def set_model(self, model: torch.nn.Module):
        self._model = model
    
    def add_graph(self, example_inputs):
        try:
            self._writer.add_graph(self._model, example_inputs)
            self._writer.flush()
        except Exception as e:
            print(f"[Logger] add_graph failed: {e}")
        
    def path_of(self, file_name):
        return os.path.join(self.log_dir, file_name)
    
    def describe(self, name, values, episode=-1, step=-1):
        mean = np.round(np.mean(values), 3)
        std = np.round(np.std(values), 3)
        desc = "{} is {} (+/-{})".format(name, mean, std)
        if episode > 0:
            print("At episode {}, {}".format(episode, desc))
        elif step > 0:
            print("At step {}, {}".format(step, desc))
    
    def plot(self, self_name, name, values, interval=10):
        indices = list(range(0, len(values), interval))
        means = []
        stds = []
        for i in indices:
            _values = values[i: i + interval]
            means.append(np.mean(_values))
            stds.append(np.std(_values))
            
        means = np.array(means)
        stds = np.array(stds)
        
        plt.figure()
        plt.title("{} History".format(name))
        plt.grid()
        plt.fill_between(indices, means - stds, means + stds, alpha=0.1)
        plt.plot(indices, means, "o-", label="{} per {}".format(name.lower(), interval))
        plt.legend(loc="best")
        plt.show()
        
    def write(self, index, name, value):
        self._writer.add_scalar(name, value, global_step=index)
        self._writer.flush()
        
    def write_image(self, index, name, frames):
        if len(frames) == 0:
            return
        last_frames = [f.copy() for f in frames]
        last = last_frames[-1]
        
        if np.min(last)<0:
            scale = 127 / np.max(np.abs(last))
            offset = 128
        else:
            scale = 255 / np.max(1e-8, np.max(last))
            offset = 0
        proc = []
        for f in last_frames:
            arr = (f*scale+offset).astype(np.uint8)
            proc.append(arr)
            
        imgs = np.stack(proc, axis=0)[:,None, :, :]/255
        imgs_tensor = torch.from_numpy(imgs.astype(np.float32))
        
        self._writer.add_images(f"frames_at_training_{index}", imgs_tensor, global_step=index)
        self._writer.add_images(name, imgs_tensor[0], global_step=index)
        self._writer.flush()
        
    def close(self):
        self._writer.close()
