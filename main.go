package dialogflow

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"net/http"

	// Ensure this package is correctly installed: go get google.golang.org/genai
	"google.golang.org/genai"
)

// ---------------------------
// Dialogflow Request/Response
// ---------------------------

type WebhookRequest struct {
	QueryResult QueryResult `json:"queryResult"`
}

type QueryResult struct {
	Intent     Intent                 `json:"intent"`
	Parameters map[string]interface{} `json:"parameters"`
}

type Intent struct {
	DisplayName string `json:"displayName"`
}

type WebhookResponse struct {
	FulfillmentText string `json:"fulfillmentText"`
}

// ---------------------------
// Main Cloud Function Handler
// ---------------------------

func DialogflowFulfillmentIATACode(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")

	var req WebhookRequest
	// Check for a POST request body
	if r.Body == nil {
		http.Error(w, "Bad Request: Missing request body", http.StatusBadRequest)
		return
	}

	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		log.Printf("Error decoding request: %v", err)
		http.Error(w, "Bad Request: Invalid JSON", http.StatusBadRequest)
		return
	}
	defer r.Body.Close() // Ensure the body is closed

	flightQuery, ok := req.QueryResult.Parameters["city_details"].(string)
	if !ok || flightQuery == "" {
		sendResponse(w, "I couldn’t find any city details. Please provide the 'city_details' parameter.")
		return
	}

	response, err := getAirportCodeFromGemini(r.Context(), flightQuery)
	if err != nil {
		log.Printf("Gemini API error: %v", err)
		sendResponse(w, "There was an issue retrieving that information. Please try again later.")
		return
	}

	sendResponse(w, response)
}

// ---------------------------
// Gemini Query Function
// ---------------------------

func getAirportCodeFromGemini(ctx context.Context, city string) (string, error) {
	// 1. Initialize Gemini client (uses ADC or GEMINI_API_KEY automatically)
	cc := &genai.ClientConfig{APIKey: "AIzaSyBk0l0mppq986MR3B17T6UwTOo6bo4d3iE"}
	client, err := genai.NewClient(ctx, cc)
	if err != nil {
		log.Printf("Failed to create Gemini client: %v", err)
		return "", fmt.Errorf("gemini client error: %w", err)
	}

	prompt := fmt.Sprintf(`
Act as a travel agent. Provide the most accurate and up-to-date IATA Code for:
"%s", no other text, just IATA Code only`, city)

	// 2. EXPLICITLY build the []*genai.Content slice required by the function signature.
	contents := []*genai.Content{
		{
			Parts: []*genai.Part{
				{Text: prompt},
			},
			// The role is optional for single-turn user prompts but good practice.
			//Role: genai.RoleUser,
		},
	}

	// 3. Call GenerateContent with the 4-argument signature: ctx, model, contents, config
	resp, err := client.Models.GenerateContent(
		ctx,
		"gemini-2.5-flash",
		contents, // Explicit []*genai.Content
		nil,      // Explicit *genai.GenerateContentConfig
	)
	if err != nil {
		return "", fmt.Errorf("Gemini content generation failed: %w", err)
	}

	// 4. Validate and Extract
	if len(resp.Candidates) == 0 || resp.Candidates[0].Content == nil || len(resp.Candidates[0].Content.Parts) == 0 {
		return "I couldn't retrieve a valid policy response. Try rephrasing the flight details.", nil
	}

	// Use the Text field directly (correct for this SDK version)
	text := resp.Candidates[0].Content.Parts[0].Text

	if text == "" {
		return "The AI generated content, but it was not plain text or was empty. Try rephrasing.", nil
	}

	return text, nil
}

// ---------------------------
// JSON Helper Response
// ---------------------------

func sendResponse(w http.ResponseWriter, fulfillmentText string) {
	resp := WebhookResponse{FulfillmentText: fulfillmentText}

	jsonResponse, err := json.Marshal(resp)
	if err != nil {
		log.Printf("Marshal error: %v", err)
		http.Error(w, "Internal Server Error", http.StatusInternalServerError)
		return
	}

	_, _ = w.Write(jsonResponse)
}
