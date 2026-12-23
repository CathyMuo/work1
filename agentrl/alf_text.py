# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# [agentrl] 本文件改写自 verl-agent 提交 20bd331 的四处代码：
# [agentrl] - agent_system/environments/prompts/alfworld.py：两个提示模板，逐字照搬
# [agentrl] - agent_system/environments/env_package/alfworld/projection.py：动作解析，规则不变，改成一次处理一条
# [agentrl] - recipe/GraphGPO/alfworld_envs.py：位置、手持物、物品去向的跟踪，规则不变；
# [agentrl]   原来对不上时用 assert 让整个训练中断，这里改为记一次异常后继续
# [agentrl] - recipe/GraphGPO/graphgpo_env_manager.py 与 agent_system/memory/memory.py：观测、状态和历史的拼法，规则不变
"""ALFWorld 的文本处理：提示模板、动作解析、状态跟踪。只用标准库，可以单独测试。"""
import re

ALFWORLD_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment.
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

ALFWORLD_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

TASK_MARK = "Your task is to: "


def project_action(text):
    """从模型回答里取动作。返回 (交给环境的动作, 格式是否有效)。"""
    original_str = text
    action = text.lower()
    start_tag, end_tag = "<action>", "</action>"
    start_idx = action.find(start_tag)
    end_idx = action.find(end_tag)
    if start_idx == -1 or end_idx == -1:
        # 找不到动作标签：交最后 30 个字符给环境，环境会回 "Nothing happens"
        return action[-30:], False
    action = action[start_idx + len(start_tag):end_idx].strip().lower()
    valid = True
    if original_str.find("<think>") == -1 or original_str.find("</think>") == -1:
        valid = False
    if re.search(r"[\u4e00-\u9fff]", original_str):
        valid = False
    return action, valid


class StateTracker:
    """记住当前位置、手上的东西、东西被挪到哪里、加热冷却清洗的状态。"""

    def __init__(self):
        self.history_items = {}
        self.location = "middle of a room"
        self.holding = "nothing"
        self.item_location = {}
        self.done = False
        self.anomalies = 0

    # -------------------------------------------------------- 更新
    def update(self, action, obs, done):
        if ("Nothing happens" not in obs) and (not self.done):
            self._update_item_state(action, obs)
            self._update_position(action, obs)
            self._update_held_items(action, obs)
        self.done = bool(done)

    def _update_item_location(self, old_holding):
        obj = old_holding
        if obj == "nothing":
            obj = self.holding
        if obj == "nothing":
            self.anomalies += 1
            return
        if obj not in self.item_location:
            if self.holding != obj:
                self.anomalies += 1
            self.item_location[obj] = {"old_location": self.location, "new_location": self.location}
        else:
            if old_holding == obj:
                self.item_location[obj]["new_location"] = self.location
            elif self.holding == obj:
                self.item_location[obj]["new_location"] = self.item_location[obj]["old_location"]

    def _update_item_state(self, action, obs):
        action = action.lower().strip()
        match = re.match(r"^(heat|cool|clean|slice)\s+([\w\s\d]+?)(?:\s+with\s+[\w\s\d]+)?$", action)
        if not match:
            return
        verb, obj = match.groups()
        obj = obj.strip()
        if verb not in obs:
            return
        if obj not in self.history_items:
            self.history_items[obj] = {"heated": False, "cooled": False, "cleaned": False, "slice": False}
        self.history_items[obj][{"heat": "heated", "cool": "cooled", "clean": "cleaned", "slice": "sliced"}[verb]] = True

    def _update_position(self, action, obs):
        action = action.lower().strip()
        match = re.match(r"^go to\s+(.+)$", action)
        if not match:
            return
        target_location = match.group(1).strip()
        if target_location not in obs:
            self.anomalies += 1
        self.location = target_location

    def _update_held_items(self, action, obs):
        action = action.lower().strip()
        old_holding = self.holding

        match_take = re.match(r"^take\s+(.+?)(?:\s+from\s+.+)?$", action)
        if match_take:
            obj = match_take.group(1).strip()
            if self.holding != "nothing":
                self.anomalies += 1
            if obj in obs:
                self.holding = obj

        match_drop = re.match(r"^drop\s+(.+)$", action)
        if match_drop:
            obj = match_drop.group(1).strip()
            if obj in obs:
                self.holding = "nothing"

        match_put = re.match(r"^(put|place)\s+(.+?)\s+(?:in|on)\s+.+$", action)
        if match_put:
            obj = match_put.group(2).strip()
            if obj in obs:
                self.holding = "nothing"

        match_move = re.match(r"^move\s+(.+?)(?:\s+to\s+.+)?$", action)
        if match_move:
            obj = match_move.group(1).strip()
            if self.holding != obj:
                self.anomalies += 1
            if obj in obs:
                self.holding = "nothing"

        if old_holding != self.holding:
            self._update_item_location(old_holding)

    # -------------------------------------------------------- 拼成文字
    def describe(self):
        """返回 (位置与手持物一句, 物品去向一句)。拼法与 get_location_holding 相同。"""
        holding_state_holding = ""
        for k, v in self.history_items.items():
            if k in self.holding:
                for s, ok in v.items():
                    if ok:
                        holding_state_holding += f"{s} "
        if holding_state_holding != "":
            holding_state_holding = f"({holding_state_holding.strip()})"
        elif self.holding != "nothing":
            holding_state_holding = "(unprocessed)"

        obs_item_location = ""
        for obj, location in self.item_location.items():
            holding_state = ""
            if obj in self.history_items:
                for s, ok in self.history_items[obj].items():
                    if ok:
                        holding_state += f"{s} "
            if holding_state != "":
                holding_state = f"({holding_state.strip()})"
            else:
                holding_state = "(unprocessed)"
            moved = location["old_location"] != location["new_location"]
            if moved or (holding_state != "(unprocessed)" and self.holding != obj):
                obs_item_location += f"{obj}"
                obs_item_location += f"{holding_state} from {location['old_location']} move to {location['new_location']};"
        if obs_item_location != "":
            obs_item_location = f"History moving list by you: {obs_item_location}"
        return f"Location: {self.location}. Items in hand (status): {self.holding}{holding_state_holding}.", obs_item_location


def compose(obs, tracker, admissible):
    """返回 (给模型看的观测, 建状态图用的状态)。状态 = 观测 + 排序后的可选动作。"""
    loc, items = tracker.describe()
    text = f"{obs} {loc} {items}"
    return text, f"{text} {','.join(sorted(admissible))}"


def extract_task(obs):
    start = obs.find(TASK_MARK)
    if start == -1:
        raise ValueError("第一条观测里没有任务描述")
    return obs[start + len(TASK_MARK):].strip()


def build_prompt(task, history, current_obs, admissible, history_length):
    """history 是 [(当时的观测, 动作), ...]，包括替模型走的那几步。"""
    actions = "\n ".join(f"'{s}'" for s in admissible if s != "help")
    if not history or history_length <= 0:
        return ALFWORLD_TEMPLATE_NO_HIS.format(current_observation=current_obs, admissible_actions=actions)
    recent = history[-history_length:]
    start_idx = len(history) - len(recent)
    lines = [f"[Observation {start_idx + j + 1}: '{o}', Action {start_idx + j + 1}: '{a}']" for j, (o, a) in enumerate(recent)]
    return ALFWORLD_TEMPLATE.format(
        task_description=task, step_count=len(history), history_length=len(recent), action_history="\n".join(lines),
        current_step=len(history) + 1, current_observation=current_obs, admissible_actions=actions)
