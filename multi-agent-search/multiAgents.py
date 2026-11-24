# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        # Generate the state after Pacman takes this action
        successor = currentGameState.generatePacmanSuccessor(action)

        # Check if Pacman wins or loses
        if successor.isWin():
            return float("inf")

        if successor.isLose():
            return float("-inf")

        # Get information about the new state
        position = successor.getPacmanPosition()
        food = successor.getFood().asList()
        ghosts = successor.getGhostStates()

        # Start with the game's score
        score = successor.getScore()

        # Prefer states with less food remaining
        score -= 4 * len(food)

        # Prefer moving toward the closest food
        if food:
            closestFood = min(
                manhattanDistance(position, dot)
                for dot in food
            )

            score += 10 / (closestFood + 1)

        # Avoid dangerous ghosts
        for ghost in ghosts:
            ghostPosition = ghost.getPosition()
            distance = manhattanDistance(position, ghostPosition)

            if ghost.scaredTimer > 0:
                # Scared ghosts can be eaten
                score += 5 / (distance + 1)

            elif distance <= 1:
                # Dangerous ghost very close to Pacman
                score -= 200

            else:
                score -= 2 / distance

        # Discourage Pacman from standing still
        if action == Directions.STOP:
            score -= 10

        return score



def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)


class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """

        # Recursive function that evaluates future states
        def minimax(state, depth, agentIndex):

            # Stop searching at terminal states or maximum depth
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state)

            actions = state.getLegalActions(agentIndex)

            if not actions:
                return self.evaluationFunction(state)

            # Determine which agent moves next
            nextAgent = (agentIndex + 1) % state.getNumAgents()

            # Increase depth only when all agents have moved
            nextDepth = depth

            if nextAgent == 0:
                nextDepth += 1

            # Pacman tries to maximize the score
            if agentIndex == 0:
                bestScore = float("-inf")

                for action in actions:
                    successor = state.generateSuccessor(agentIndex, action)

                    score = minimax(successor, nextDepth, nextAgent)

                    bestScore = max(bestScore, score)

                return bestScore

            # Ghosts try to minimize Pacman's score
            else:
                bestScore = float("inf")

                for action in actions:
                    successor = state.generateSuccessor(agentIndex, action)

                    score = minimax(successor, nextDepth, nextAgent)

                    bestScore = min(bestScore, score)

                return bestScore

        # Choose the best action for Pacman
        bestScore = float("-inf")
        bestAction = Directions.STOP

        nextAgent = 1 % gameState.getNumAgents()
        nextDepth = 1 if nextAgent == 0 else 0

        for action in gameState.getLegalActions(0):
            successor = gameState.generateSuccessor(0, action)

            score = minimax(successor, nextDepth, nextAgent)

            if score > bestScore:
                bestScore = score
                bestAction = action

        return bestAction



class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """

        def alphabeta(state, depth, agentIndex, alpha, beta):

            # Stop conditions
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state)

            actions = state.getLegalActions(agentIndex)

            if not actions:
                return self.evaluationFunction(state)

            # Determine the next agent and depth
            nextAgent = (agentIndex + 1) % state.getNumAgents()
            nextDepth = depth

            if nextAgent == 0:
                nextDepth += 1

            # MAX player (Pacman)
            if agentIndex == 0:
                bestScore = float("-inf")

                for action in actions:
                    successor = state.generateSuccessor(agentIndex, action)

                    score = alphabeta(
                        successor, nextDepth, nextAgent, alpha, beta
                    )

                    bestScore = max(bestScore, score)

                    # Prune branches that cannot improve the result
                    if bestScore > beta:
                        return bestScore

                    alpha = max(alpha, bestScore)

                return bestScore

            # MIN player (Ghost)
            else:
                bestScore = float("inf")

                for action in actions:
                    successor = state.generateSuccessor(agentIndex, action)

                    score = alphabeta(
                        successor, nextDepth, nextAgent, alpha, beta
                    )

                    bestScore = min(bestScore, score)

                    # Prune branches that cannot improve the result
                    if bestScore < alpha:
                        return bestScore

                    beta = min(beta, bestScore)

                return bestScore

        # Choose the best action at the root
        alpha = float("-inf")
        beta = float("inf")

        bestScore = float("-inf")
        bestAction = Directions.STOP

        nextAgent = 1 % gameState.getNumAgents()
        nextDepth = 1 if nextAgent == 0 else 0

        for action in gameState.getLegalActions(0):
            successor = gameState.generateSuccessor(0, action)

            score = alphabeta(
                successor, nextDepth, nextAgent, alpha, beta
            )

            if score > bestScore:
                bestScore = score
                bestAction = action

            alpha = max(alpha, bestScore)

        return bestAction



class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """

        def expectimax(state, depth, agentIndex):

            # Stop conditions
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state)

            actions = state.getLegalActions(agentIndex)

            if not actions:
                return self.evaluationFunction(state)

            # Determine the next agent and depth
            nextAgent = (agentIndex + 1) % state.getNumAgents()
            nextDepth = depth

            if nextAgent == 0:
                nextDepth += 1

            # MAX player (Pacman)
            if agentIndex == 0:
                bestScore = float("-inf")

                for action in actions:
                    successor = state.generateSuccessor(agentIndex, action)

                    score = expectimax(successor, nextDepth, nextAgent)

                    bestScore = max(bestScore, score)

                return bestScore

            # Chance node (Ghost)
            else:
                totalScore = 0

                for action in actions:
                    successor = state.generateSuccessor(agentIndex, action)

                    score = expectimax(successor, nextDepth, nextAgent)

                    totalScore += score

                # All ghost actions have equal probability
                return totalScore / len(actions)

        # Choose the best action for Pacman
        bestScore = float("-inf")
        bestAction = Directions.STOP

        nextAgent = 1 % gameState.getNumAgents()
        nextDepth = 1 if nextAgent == 0 else 0

        for action in gameState.getLegalActions(0):
            successor = gameState.generateSuccessor(0, action)

            score = expectimax(successor, nextDepth, nextAgent)

            if score > bestScore:
                bestScore = score
                bestAction = action

        return bestAction



def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: <write something here so we know what you did>
    """

    # Winning and losing states
    if currentGameState.isWin():
        return float("inf")

    if currentGameState.isLose():
        return float("-inf")

    # Get information about the current state
    position = currentGameState.getPacmanPosition()
    food = currentGameState.getFood().asList()
    ghosts = currentGameState.getGhostStates()
    capsules = currentGameState.getCapsules()

    # Start with the game's score
    score = currentGameState.getScore()

    # Prefer having less food remaining
    score -= 4 * len(food)

    # Prefer being close to food
    if food:
        closestFood = min(
            manhattanDistance(position, dot)
            for dot in food
        )

        score += 10 / (closestFood + 1)

    # Encourage eating power capsules
    score -= 15 * len(capsules)

    # Evaluate ghost positions
    for ghost in ghosts:
        ghostPosition = ghost.getPosition()
        distance = manhattanDistance(position, ghostPosition)

        if ghost.scaredTimer > 0:
            # Reward approaching scared ghosts
            score += 20 / (distance + 1)

        elif distance <= 1:
            # Strong penalty near dangerous ghosts
            score -= 200

        else:
            score -= 2 / distance

    return score


# Abbreviation
better = betterEvaluationFunction
