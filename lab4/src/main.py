from td3_agent_CarRacing import CarRacingTD3Agent

if __name__ == '__main__':
	# my hyperparameters, you can change it as you like
	config = {
		"gpu": True,
		"training_steps": 1e8,
		"gamma": 0.99,
		"tau": 0.005,
		"batch_size": 32,
		"warmup_steps": 1000,
		"total_episode": 100000,
		"lra": 1e-5,
		"lrc": 4.5e-5,
		"replay_buffer_capacity": 5000,
		"logdir": 'log/CarRacing/td3_exploration_noise/',
		"update_freq": 2,
		"eval_interval": 100,
		"eval_episode": 10,
	}
	agent = CarRacingTD3Agent(config)
	#agent.load('log/CarRacing/td3_test_new/model_281155_442.pth')#1 model_526766_357 #2 model_145958_450 #3 model_587247_287 #4 model_1872929_105
	#agent.load('log/CarRacing/td3_no_noise/model_116510_37.pth')
	#agent.load('log/CarRacing/td3_no_delay_update/model_93464_224.pth')
	#agent.load('log/CarRacing/td3_revised_reward/model_40473_179.pth')
	#agent.load('log/CarRacing/td3_exploration_noise/model_21295_818.pth')
	agent.train()
	#agent.load_and_evaluate("log/CarRacing/td3_test_new/model_215602_843.pth")


