import tensorflow as tf

import numpy as np            

import matplotlib.pyplot as plt

 

# STEP 1: LOAD IMAGE DATASET

 

# MNIST contains handwritten digit images from 0 to 9.

# Each image has 28 rows and 28 columns.

# Example: One image shape = (28, 28).

 

(x_train, _), (_, _) = tf.keras.datasets.mnist.load_data()

 

# Convert pixel values from 0-255 into the range 0-1.

# Example: 255 / 255 = 1.0

# Example: 128 / 255 = 0.502

# Normalization helps the neural network learn more easily.

 

x_train = x_train.astype("float32") / 255.0

 

# Convert each 28x28 image into 784 values.

# 28 * 28 = 784

# Example: [[0, 255], [128, 64]]

# becomes [0, 255, 128, 64] before normalization.

# We flatten images because this simple GAN uses Dense layers.

 

x_train = x_train.reshape(-1, 784)

 

 

# STEP 2: CREATE GENERATOR MODEL

 

# Generator creates fake digit images from random numbers.

# Input = 100 random numbers.

# Output = 784 pixel values representing a 28x28 image.

 

generator = tf.keras.Sequential([

 

    # Input layer accepts 100 random values.

    tf.keras.layers.Input(shape=(100,)),

 

    # Dense layer learns patterns for creating digit images.

    # ReLU changes negative outputs to zero.

    # Example: ReLU(-3) = 0, ReLU(5) = 5.

    tf.keras.layers.Dense(128, activation="relu"),

 

    # Output layer generates 784 pixel values.

    # Sigmoid produces values between 0 and 1.

    # Example: [0.2, 0.8, 0.5, ...]

    # 784 values can be reshaped into a 28x28 image.

    tf.keras.layers.Dense(784, activation="sigmoid")

])

 

 

# STEP 3: CREATE DISCRIMINATOR MODEL

 

# Discriminator checks whether an image is real or fake.

# Input = 784 pixel values.

# Output = probability between 0 and 1.

# Output close to 1 means real.

# Output close to 0 means fake.

 

discriminator = tf.keras.Sequential([

 

    # Accept one flattened image containing 784 pixels.

    tf.keras.layers.Input(shape=(784,)),

 

    # Learn image features to identify real and fake digits.

    tf.keras.layers.Dense(128, activation="relu"),

 

    # One neuron predicts whether an image is real.

    # Example: 0.9 = likely real.

    # Example: 0.1 = likely fake.

    tf.keras.layers.Dense(1, activation="sigmoid")

])

 

 

# STEP 4: CREATE LOSS FUNCTION AND OPTIMIZERS

 

# Binary Crossentropy measures real/fake prediction errors.

# Discriminator wants:

# Real image -> 1

# Fake image -> 0

#

# Generator wants the Discriminator to predict:

# Fake image -> 1

#

# Example:

# Fake image predicted as 0.1:

# Generator has high loss because it failed to fool Discriminator.

#

# Fake image predicted as 0.9:

# Generator has low loss because it successfully fooled Discriminator.

 

loss_function = tf.keras.losses.BinaryCrossentropy()

 

# Adam optimizer updates weights to reduce errors.

# Learning rate 0.0002 controls the size of weight updates.

# Adam also adapts updates using past gradients.

# A smaller learning rate generally produces smaller updates.

 

g_optimizer = tf.keras.optimizers.Adam(0.0002)

d_optimizer = tf.keras.optimizers.Adam(0.0002)

 

 

# STEP 5: TRAIN GENERATOR AND DISCRIMINATOR

 

epochs = 20

batch_size = 128

 

# Convert training images into batches.

# Example: 128 real images are processed together.

# shuffle mixes images before training.

# drop_remainder keeps batch sizes consistent.

 

dataset = tf.data.Dataset.from_tensor_slices(x_train)

dataset = dataset.shuffle(60000).batch(batch_size, drop_remainder=True)

 

for epoch in range(epochs):

 

    for real_images in dataset:

 

        # Generate 128 sets of random input numbers.

        # Shape = (128, 100).

        # Each set contains 100 random numbers.

        # Example: [0.2, -0.5, 1.1, ...]

        # These random values are called latent vectors.

 

        noise = tf.random.normal((batch_size, 100))

 

        # GradientTape records mathematical operations.

        # It is used to calculate gradients automatically.

        #

        # Gradient means how much the loss changes

        # when a model weight changes.

        #

        # Example:

        # Weight = 0.5, Loss = 0.8

        # Weight = 0.6, Loss = 1.0

        #

        # Approximate gradient:

        # (1.0 - 0.8) / (0.6 - 0.5) = 2.0

        #

        # Positive gradient means increasing this weight

        # increases the loss in this example.

        #

        # g_tape tracks Generator calculations.

        # d_tape tracks Discriminator calculations.

 

        with tf.GradientTape() as g_tape, tf.GradientTape() as d_tape:

 

            # Generator converts random numbers into fake images.

            # Input shape  = (128, 100)

            # Output shape = (128, 784)

 

            fake_images = generator(noise, training=True)

 

            # Discriminator checks original MNIST images.

            # Example prediction: 0.95 means likely real.

 

            real_output = discriminator(real_images, training=True)

 

            # Discriminator checks generated images.

            # Example prediction: 0.15 means likely fake.

 

            fake_output = discriminator(fake_images, training=True)

 

            # Discriminator loss for real images:

            # Correct answer = 1.

            # ones_like creates labels containing 1.

            # Example: [1, 1, 1, 1]

 

       
            real_loss = loss_function(

                tf.ones_like(real_output),
                
                real_output

            )

 

            # Discriminator loss for fake images:

            # Correct answer = 0.

            # zeros_like creates labels containing 0.

            # Example: [0, 0, 0, 0]

 

            fake_loss = loss_function(

                tf.zeros_like(fake_output),

                fake_output

            )

 

            # Total Discriminator loss.

            # It learns to classify both real and fake images.

 

            d_loss = real_loss + fake_loss

 

            # Generator loss:

            # We use labels 1 because Generator wants fake

            # images to be classified as real.

            #

            # Example:

            # Discriminator predicts fake image = 0.2.

            # Generator wants to increase this toward 1.

 

            g_loss = loss_function(

                tf.ones_like(fake_output),

                fake_output

            )

 

        # STEP 5.1: CALCULATE GENERATOR GRADIENTS

 

        # Why calculate gradients?

        # To find how each Generator weight affects its loss.

        #

        # generator.trainable_variables returns a list

        # of all trainable weight and bias tensors.

        #

        # Our Generator contains two Dense layers:

        #

        # Dense 1: 100 inputs -> 128 neurons

        # Weight shape = (100, 128)

        # Bias shape = (128,)

        #

        # Dense 2: 128 inputs -> 784 neurons

        # Weight shape = (128, 784)

        # Bias shape = (784,)

        #

        # Therefore, generator.trainable_variables

        # contains 4 tensors:

        #

        # [weight1, bias1, weight2, bias2]

        #

        # These tensors contain the actual numeric values

        # that the Generator learns during training.

        #

        # Example of a small weight tensor:

        # [[0.2, -0.4],

        #  [0.5,  0.1]]

        #

        # gradient() calculates the derivative of g_loss

        # with respect to each trainable variable.

        #

        # Formula:

        # Gradient = d(Loss) / d(Weight)

        #

        # Example:

        # Weight = 0.5

        # Gradient = 2.0

        #

        # This means increasing the weight slightly

        # would increase the loss at the current point.

        #

        # The result g_gradients is a list of gradient

        # tensors with the same shapes as Generator variables.

        #

        # It does NOT update the weights yet.

        # It only calculates the gradients.

 

        g_gradients = g_tape.gradient(

            g_loss,

            generator.trainable_variables

        )

 

        # STEP 5.2: CALCULATE DISCRIMINATOR GRADIENTS

 

        # discriminator.trainable_variables returns

        # all trainable weights and biases of Discriminator.

        #

        # Discriminator contains two Dense layers:

        #

        # Dense 1: 784 inputs -> 128 neurons

        # Weight shape = (784, 128)

        # Bias shape = (128,)

        #

        # Dense 2: 128 inputs -> 1 neuron

        # Weight shape = (128, 1)

        # Bias shape = (1,)

        #

        # Therefore, discriminator.trainable_variables

        # also contains 4 tensors:

        #

        # [weight1, bias1, weight2, bias2]

        #

        # d_tape.gradient() calculates how each

        # Discriminator weight affects d_loss.

        #

        # Example:

        # Weight = 0.8

        # Gradient = -0.5

        #

        # Negative gradient means increasing the weight

        # slightly would decrease the loss locally.

        #

        # These gradients help the optimizer improve

        # the Discriminator's real/fake predictions.

        #

        # This line only calculates gradients.

        # It does not change the weights.

 

        d_gradients = d_tape.gradient(

            d_loss,

            discriminator.trainable_variables

        )

 

        # STEP 5.3: UPDATE GENERATOR WEIGHTS

 

        # Why update Generator weights?

        #

        # Generator initially creates random-looking images.

        # Its weights must change to learn digit patterns.

        #

        # Example using simple Gradient Descent:

        #

        # Old weight = 0.5

        # Gradient = 2.0

        # Learning rate = 0.1

        #

        # Formula:

        # New weight = Old weight - Learning rate * Gradient

        #

        # New weight = 0.5 - (0.1 * 2.0)

        # New weight = 0.3

        #

        # This example shows basic Gradient Descent.

        # Our code uses Adam, which calculates updates

        # differently using gradient history.

        #

        # zip() combines gradients with their variables.

        #

        # Example:

        # Gradients = [0.2, -0.3]

        # Weights   = [0.5,  0.8]

        #

        # zip() creates pairs:

        # (0.2, 0.5)

        # (-0.3, 0.8)

        #

        # In the actual code, each item is a tensor.

        #

        # apply_gradients() uses these pairs to update

        # Generator weights and biases using Adam.

        #

        # Goal:

        # Generate images that the Discriminator

        # is more likely to classify as real.

        #

        # Updating weights does not guarantee that

        # every individual image improves immediately.



        '''
       
        zip([1,2,3], [6,7,8]) -> [(1,6),(2,7)]
        '''

        g_optimizer.apply_gradients(

            zip(g_gradients, generator.trainable_variables)

        )

 

        # STEP 5.4: UPDATE DISCRIMINATOR WEIGHTS

 

        # Why update Discriminator weights?

        #

        # Discriminator must learn the differences

        # between real MNIST images and generated images.

        #

        # Example:

        # Real image predicted as 0.3 -> Incorrect

        # Fake image predicted as 0.9 -> Incorrect

        #

        # Discriminator loss will be high.

        #

        # d_gradients tells the optimizer how its

        # weights affect the classification loss.

        #

        # zip() pairs each gradient tensor

        # with its corresponding weight or bias tensor.

        #

        # apply_gradients() updates the Discriminator

        # weights and biases using Adam.

        #

        # Goal:

        # Real image prediction -> close to 1

        # Fake image prediction -> close to 0

        #

        # Both models are trained repeatedly:

        #

        # Generator -> tries to create realistic images.

        # Discriminator -> tries to detect fake images.

        #

        # This competition helps Generator learn

        # the patterns of handwritten digits.

 

        d_optimizer.apply_gradients(

            zip(d_gradients, discriminator.trainable_variables)

        )

 

    # Display losses after each epoch.

    # These are losses from the final batch of the epoch.

 

    print(

        f"Epoch {epoch+1}/{epochs} "

        f"Generator Loss: {g_loss.numpy():.4f} "

        f"Discriminator Loss: {d_loss.numpy():.4f}"

    )

 

 

# STEP 6: GENERATE NEW IMAGES

 

# Generate 5 random inputs.

# Each input contains 100 random numbers.

# Generator uses these to create 5 new digit images.

 

noise = tf.random.normal((5, 100))

 

# predict() generates images using learned weights.

# Output shape = (5, 784).

# The Discriminator is not needed for image generation.

 

generated_images = generator.predict(noise)

 

# Convert 784 pixel values back into 28x28 images.

# Example: (5, 784) becomes (5, 28, 28).

 

generated_images = generated_images.reshape(5, 28, 28)

 

# Display the 5 generated images.

for i in range(5):

 

    plt.subplot(1, 5, i+1)

 

    # Display grayscale digit image.

    plt.imshow(generated_images[i], cmap="gray")

 

    # Remove x-axis and y-axis values.

    plt.axis("off")

 

plt.show()

