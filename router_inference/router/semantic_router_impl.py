# SPDX-FileCopyrightText: Copyright contributors to the RouterArena project
# SPDX-License-Identifier: Apache-2.0

"""Semantic Router (Aurelio) implementation for RouterArena evaluation.

This router uses the semantic-router library to route queries to different models
based on semantic similarity to predefined route patterns.
"""

from typing import List

from router_inference.router.base_router import BaseRouter
from semantic_router import Route
from semantic_router.encoders import OpenAIEncoder
from semantic_router.routers import SemanticRouter

import json


class SemanticRouterImpl(BaseRouter):
    """
    Semantic Router implementation using Aurelio's semantic-router library.
    
    This router creates semantic routes for each model in the config and
    selects the most appropriate model based on semantic similarity of the query.
    """

    def __init__(self, router_name: str):
        """
        Initialize the Semantic Router.
        
        Args:
            router_name: Name of the router (used to load config file)
        """
        super().__init__(router_name)
        
        # Initialize encoder (using OpenAI embeddings)
        self.encoder = OpenAIEncoder()
        
        # Create routes for each model
        self.routes = self._create_routes()
        
        # Initialize semantic router
        self.semantic_router = SemanticRouter(
            encoder=self.encoder,
            routes=self.routes,
            auto_sync="local"
        )
        
        # Fallback model (first model in config)
        self.fallback_model = self.models[0]
    
    def _create_routes(self) -> List[Route]:
        """
        Create semantic routes for each model in the config.
        
        Each model gets a route with example utterances that represent
        the types of queries that should be routed to that model.
        
        Returns:
            List of Route objects
        """
        routes = []
        with open("/home/delfia-n-a-putri/Documents/Work/GEN_AI/playground/docsssssssss/Router Survey/RouterArena/router_inference/router/utterances.json", 'r', encoding='utf-8') as file:
            model_utterances = json.load(file)
        # Create routes for models that are in the config
        for model_name in self.models:
            if model_name in model_utterances:
                route = Route(
                    name=model_name,
                    utterances=model_utterances[model_name]
                )
                routes.append(route)
            else:
                # For models not in our predefined list, create a generic route
                route = Route(
                    name=model_name,
                    utterances=[
                        f"Query suitable for {model_name}",
                        f"Task appropriate for {model_name}",
                        f"Question for {model_name}",
                    ]
                )
                routes.append(route)
        
        return routes
    
    def _get_prediction(self, query: str) -> str:
        """
        Get the model prediction for a given query using semantic routing.
        
        Args:
            query: The input query string
        
        Returns:
            Name of the selected model
        """
        # Use semantic router to get the route
        route_choice = self.semantic_router(query)
        
        # If a route was found, return the model name
        if route_choice and route_choice.name:
            return route_choice.name
        
        # Fallback to the first model if no route matches
        return self.fallback_model
