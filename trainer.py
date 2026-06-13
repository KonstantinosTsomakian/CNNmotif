import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score
from tqdm import tqdm
from early_stopage import EarlyStopping
import numpy as np
import pandas as pd

from torch.optim.lr_scheduler import StepLR
from torch.optim.lr_scheduler import CosineAnnealingLR
import os 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



################## This is a simple trainer. It takes a model that outputs only a single logit ####################
# It can be used both for classsification and regression
#####################################################################
class simple_trainer_with_embed:
	def __init__(self, model, train_loader, test_loader,
					epochs=5, lr=0.001, weight_decay = 0, stopper_delta = 0.01, mode = 'classify', return_probs = False, use_early_stopping = True):
  

		self.model = model
		self.train_loader = train_loader 
		self.test_loader = test_loader
		self.epochs = epochs
		self.optimizer = torch.optim.AdamW(model.parameters(),lr, weight_decay=weight_decay) # Define the optimizer
		self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
		self.model.to(self.device)  # Move model to GPU if available
		self.stopper_delta = stopper_delta
		self.early_stoper = EarlyStopping(patience=5, min_delta=self.stopper_delta, restore_best_weights=True,accuracy=True)
		self.use_early_stopping = use_early_stopping
		self.mode = mode
		self.return_probs = return_probs

		if self.mode == 'classify':
			self.lossfun = nn.BCEWithLogitsLoss() #Binary cross entropy loss for classification tasks
		elif self.mode == 'regress':
			self.lossfun = nn.MSELoss() 
			print('regression')
		


	def train(self):
		""" Train the model over multiple epochs """
		losses = []
		test_accuracies = []
		epoch_mean_batch_acc = []
		epoch_mean_test_losses = []

		# Loop over epochs
		for epoch in tqdm(range(self.epochs)):


			running_loss = 0.0
			self.model.train()  # Set model to training mode

			# Loop over minibatches in the train loader
			for hm in self.train_loader:
				regions, labels = hm

				regions, labels = regions.to(self.device), labels.to(self.device).to(torch.float) #Move data to device
				


				raw_logits, xembed = self.model(regions)



				## Important: The loss in binary classification is compouted from the raw logit and the tru label. Not the predicted label and the true label

				self.optimizer.zero_grad()  # Clear gradients from previous loops
				loss = (self.lossfun(raw_logits, labels))
				loss.backward()
				self.optimizer.step()

				running_loss += loss.item()
				
				 
				
				# batch_accuracy = self.batch_evaluate(X=regions, y=labels, sequence=sequence)
				# batch_acc.append(batch_accuracy)
				




			# print('classification')
			if self.mode == 'classify':
				
				epoch_acc_for_test, test_loss, total_predictions, total_test_labels, probs = self.evaluate()        
			elif self.mode == 'regress':
				epoch_acc_for_test, test_loss, total_predictions, total_test_labels = self.regress()
			
			# print(epoch_acc_for_test)

			model_weights = self.model.state_dict()
			if self.use_early_stopping:
				self.early_stoper(epoch_acc_for_test, self.model)
				if self.early_stoper.early_stop:
					model_weights = self.early_stoper.best_model_state
					break
                  
			# Append the sum of losses to the list that stores the loss from each epoch
			losses.append(running_loss / self.train_loader.batch_size)

			test_accuracies.append(epoch_acc_for_test)
			epoch_mean_test_losses.append(test_loss)
			
		if self.return_probs:
			return(test_accuracies, epoch_mean_batch_acc, losses, epoch_mean_test_losses, self.model, total_predictions, total_test_labels, probs, xembed)
		else:

			return(test_accuracies, epoch_mean_batch_acc, losses, epoch_mean_test_losses, self.model, total_predictions, total_test_labels, xembed)

			# return(losses)

				
	def evaluate(self):

		""" Evaluate the model on the test set """
		self.model.eval()  # Set model to evaluation mode

		correct = 0
		total = 0
		sum_test_loss = 0
		total_predictions = []
		total_test_labels = []
		with torch.no_grad():
			for region, label in self.test_loader:
				
				# Move data to device
				region, label = region.to(self.device), label.to(self.device).to(torch.float)

				#Compute the raw logits
				raw_logit, xembed = self.model(region)
				test_loss = self.lossfun(raw_logit, label)
				sum_test_loss += test_loss.detach().item()
				# print(test_loss)
				# print(raw_logit)
				# print(raw_logit.shape, label.shape)
                        
                

				probs = torch.sigmoid(raw_logit)
				prediction = (torch.sigmoid(raw_logit) > 0.5).long()
				total_predictions.extend(prediction.view(-1).tolist())
				total_test_labels.extend(label.view(-1).tolist())
				# print(total_test_labels)
				# print(total_predictions)
				
				
				correct += (prediction == label).sum().item()
				# print(prediction, label, correct)
				total += label.size(0)

			accuracy = 100 * correct / total
			mean_test_loss = sum_test_loss / total
			
		# print(f"Test Accuracy: {accuracy:.2f}%")
		self.model.train()  # Set model to train mode
		return(accuracy, mean_test_loss, total_predictions, total_test_labels, probs)
	
	def regress(self):
		""" Evaluate the model on the test set """
		self.model.eval()  # Set model to evaluation mode
		total_r2 = []
		total=0
		sum_test_loss = 0
		total_predictions = []
		total_test_labels = []
		with torch.no_grad():
			for region, target in self.test_loader:
				
				# Move data to device
				region, target = region.to(self.device), target.to(self.device).to(torch.float)

				#Compute the raw logits
				raw_logit, xembed = self.model(region)
				test_loss = self.lossfun(raw_logit, target)
				sum_test_loss += test_loss.detach().item()
				# print(test_loss)
				# print(raw_logit)
				# print(raw_logit.shape, label.shape)

				# prediction = F.relu(raw_logit)
				# prediction = F.leaky_relu(raw_logit)
				prediction = raw_logit

				
				total_predictions.extend(prediction.view(-1).tolist())
				total_test_labels.extend(target.view(-1).tolist())
				# print(total_test_labels)
				# print(total_predictions)
				total+=1
				
				
				
				# print(prediction, label, correct)
				
					

				r2 = r2_score(target.cpu(), prediction.cpu())
				total_r2.append(r2)

			mean_test_loss = sum_test_loss / total
			
		# print(f"Test Accuracy: {accuracy:.2f}%")
		self.model.train()  # Set model to train mode
		return(r2, mean_test_loss, total_predictions, total_test_labels)

